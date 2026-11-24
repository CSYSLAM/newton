"""The fused, concurrent PCG schedule matches the reference kernel order up to floating-point summation order."""

import unittest

import numpy as np
import pytest

newton = pytest.importorskip("newton")
wp = pytest.importorskip("warp")

from newton.solvers import coupled_high_accuracy as cha

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="The linear schedule requires CUDA")


def _run(
    reference: bool, capture: bool, reinitialize: bool = False, tangent_streams: int | None = None, retain: bool = False
):
    # A tetrahedral block pressed by a driven sphere onto the ground: it exercises the tetrahedron, SO(3), drive,
    # self-collision, surface and soft contact tangents that the default schedule runs concurrently.
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    newton.solvers.SolverStyle3D.register_custom_attributes(builder)
    inertia = wp.mat33(0.02, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0, 0.0, 0.02)
    body = builder.add_link(mass=1.0, inertia=inertia, lock_inertia=True)
    joint = builder.add_joint_prismatic(
        parent=-1,
        child=body,
        axis=(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.15, 0.15, 0.32), wp.quat_identity()),
        target_q=-0.04,
        target_ke=2000.0,
        target_kd=20.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    builder.add_articulation([joint])
    builder.add_shape_sphere(body, radius=0.1)
    builder.add_ground_plane()
    builder.add_soft_grid(
        pos=wp.vec3(0.0, 0.0, 0.006),
        rot=wp.quat_identity(),
        vel=wp.vec3(0.0),
        dim_x=3,
        dim_y=3,
        dim_z=2,
        cell_x=0.1,
        cell_y=0.1,
        cell_z=0.06,
        density=500.0,
        k_mu=2.0e4,
        k_lambda=2.0e4,
        k_damp=0.01,
        particle_radius=0.005,
    )
    model = builder.finalize(device="cuda:0")
    solver = cha.NewtonSolver(model)
    config = solver.config
    config.reference_linear_schedule = reference
    if tangent_streams is not None:
        config.tangent_streams = tangent_streams
    config.affine_body_rigidity_model = cha.AffineBodyRigidityModel.SO3_AUGMENTED_LAGRANGIAN
    config.joint_constraint_mode = cha.JointConstraintMode.AUGMENTED_LAGRANGIAN
    config.inertia_mode = cha.InertiaMode.NONE
    config.nonlinear_iterations = 3
    config.linear_iterations = 60
    config.enable_self_collision = True
    config.self_collision_radius = 0.004
    config.enable_collision_hessian_non_diagonal = True
    state, other = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    solver.sync_affine_body_state(state)
    control = model.control()
    wp.copy(control.joint_target_q, model.joint_target_q)
    wp.copy(control.joint_target_qd, model.joint_target_qd)
    pipeline = newton.CollisionPipeline(model, enable_rigid_soft_full_surface_contact=True)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)

    def two_substeps():
        for current, following in ((state, other), (other, state)):
            current.clear_forces()
            pipeline.collide(current, contacts)
            solver.step(current, following, control, contacts, 1.0 / 240.0)

    if capture:
        with wp.ScopedCapture() as recorded:
            two_substeps()
        for _ in range(10):
            wp.capture_launch(recorded.graph)
    else:
        for _ in range(10):
            two_substeps()
    if reinitialize:
        # A model change re-creates the native device context; caches sized for the old one must not be reused.
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
        for _ in range(10):
            two_substeps()
    wp.synchronize_device(model.device)
    launches = dict(solver.native_solver.source_launch_counts)
    result = state.particle_q.numpy(), state.body_q.numpy(), int(contacts.soft_contact_count.numpy()[0]), launches
    if retain:
        return result, (solver, state, other, contacts, control)
    return result


@unittest.skipUnless(wp.is_cuda_available() and cha.BACKEND == "warp", "The Warp linear schedule requires CUDA")
class TestContactTangentProducts(unittest.TestCase):
    def test_self_tangents_preserve_all_point_counts_and_strided_records(self):
        """Match dense self-contact products for two to five points through strided graph replays."""
        from newton._src.solvers.coupled_high_accuracy.core.kernels import self_collision

        device = wp.get_device("cuda:0")
        rng = np.random.default_rng(31)
        rows, records, threads = 53, 1031, 128
        contacts = np.zeros(records, dtype=self_collision.SelfContact.numpy_dtype())
        contacts["ids"].fill(-1)
        contacts["count"] = 2 + np.arange(records) % 4
        contacts["normal"] = rng.normal(size=(records, 3))
        contacts["stiffness"] = rng.uniform(0.1, 10.0, size=records)
        for i, count in enumerate(contacts["count"]):
            contacts["ids"][i, :count] = rng.integers(rows, size=count)
            contacts["weights"][i, :count] = rng.normal(size=count)
        directions = rng.normal(size=(rows, 3)).astype(np.float32)
        stored = wp.array(contacts, dtype=self_collision.SelfContact, device=device)
        direction = wp.array(directions, dtype=wp.vec3, device=device)
        counter = wp.array([records], dtype=int, device=device)
        product = wp.zeros(rows, dtype=wp.vec3, device=device)

        def run():
            product.zero_()
            wp.launch(
                self_collision.multiply_contact_tangents,
                threads,
                [stored, counter, direction, product, threads],
                device=device,
            )

        run()
        with wp.ScopedCapture(device=device) as captured:
            run()
        for active in (0, 1, records):
            with self.subTest(active=active):
                counter.assign(np.array([active], dtype=np.int32))
                wp.capture_launch(captured.graph)
                expected = np.zeros((rows, 3), dtype=np.float64)
                for contact in contacts[:active]:
                    count = int(contact["count"])
                    ids = contact["ids"][:count]
                    weights = contact["weights"][:count].astype(np.float64)
                    normal = contact["normal"].astype(np.float64)
                    total = (weights[:, None] * directions[ids]).sum(axis=0)
                    tangent = float(contact["stiffness"]) * np.dot(total, normal) * normal
                    np.add.at(expected, ids, weights[:, None] * tangent)
                scale = max(1.0, float(np.max(np.abs(expected))))
                np.testing.assert_allclose(product.numpy(), expected, rtol=2.0e-5, atol=2.0e-6 * scale)

    def test_compact_cache_preserves_products_on_graph_replay(self):
        """Keep direct tangent products through active/empty/active graph replays and replica reassignment."""
        from newton._src.solvers.coupled_high_accuracy.core.kernels import surface_contacts as surface

        _result, owners = _run(False, False, retain=True)
        core = owners[0].native_solver
        contact = core._contact._copy()
        original_count = int(core._view(contact.soft_count, wp.int32, 1).numpy()[0])
        # Exercise the surface evaluator directly, including analytic shapes in this shared fixture.
        contact.soft_particle_only_shapes = cha.Span()
        indices = core._view(contact.soft_indices, wp.vec3i, original_count).numpy()
        barycentric = core._view(contact.soft_barycentric, wp.vec3, original_count).numpy()
        shapes = core._view(contact.soft_shape, wp.int32, original_count).numpy()
        indices = wp.array(np.vstack((indices, [-1, -1, -1])), dtype=wp.vec3i, device=core.device)
        barycentric = wp.array(np.vstack((barycentric, [0, 0, 0])), dtype=wp.vec3, device=core.device)
        shapes = wp.array(np.append(shapes, 0), dtype=int, device=core.device)
        initial = original_count + 1
        contact.soft_max_count = initial
        contact.soft_indices = cha.Span(ptr=indices.ptr, size=initial)
        contact.soft_barycentric = cha.Span(ptr=barycentric.ptr, size=initial)
        contact.soft_shape = cha.Span(ptr=shapes.ptr, size=initial)
        positions = core.previous.numpy()
        positions[core.body_kind.numpy() == 0, 2] -= 0.02
        positions = wp.array(positions, dtype=wp.vec3, device=core.device)
        input_count = wp.array([initial], dtype=int, device=core.device)
        contact.soft_count = cha.Span(ptr=input_count.ptr, size=1)
        count = wp.zeros(1, dtype=int, device=core.device)
        cache = wp.empty(contact.soft_max_count, dtype=surface.CachedSurfaceTangent, device=core.device)
        direction = wp.array(
            np.random.default_rng(17).normal(size=(core.count, 3)).astype(np.float32), dtype=wp.vec3, device=core.device
        )
        # Exercise both direct and replicated additions; compaction may change replica buckets, but not their sum.
        slot_ids = np.arange(core.count, dtype=np.int32)
        slot_ids[1::2] = -1
        slots = wp.array(slot_ids, dtype=int, device=core.device)
        reference = wp.zeros(core.count, dtype=wp.vec3, device=core.device)
        product = wp.zeros_like(reference)
        reference_replicas = wp.zeros(32 * core.count, dtype=wp.vec3, device=core.device)
        replicas = wp.zeros_like(reference_replicas)
        threads = core._contact_threads(contact.soft_max_count)
        reference_force, cached_force = [wp.zeros_like(reference) for _ in range(2)]
        reference_wrench, cached_wrench = [
            wp.zeros(initial, dtype=wp.spatial_vector, device=core.device) for _ in range(2)
        ]
        reference_stiffness, cached_stiffness = [
            wp.zeros(core.count, dtype=float, device=core.device) for _ in range(2)
        ]
        reference_blocks, cached_blocks = [wp.zeros(core.count, dtype=wp.mat33, device=core.device) for _ in range(2)]

        def run():
            count.zero_()
            reference.zero_()
            product.zero_()
            reference_replicas.zero_()
            replicas.zero_()
            for array in (
                reference_force,
                cached_force,
                reference_wrench,
                cached_wrench,
                reference_stiffness,
                cached_stiffness,
                reference_blocks,
                cached_blocks,
            ):
                array.zero_()
            for kernel, outputs in (
                (surface.evaluate_surface_contact_force, [reference_force, reference_wrench]),
                (surface.add_surface_contact_stiffness_scale, [reference_stiffness]),
                (surface.add_surface_contact_preconditioner, [reference_blocks]),
            ):
                core._surface_launch("test_reference_linearization", kernel, contact, positions, 240.0, outputs)
            core._surface_launch(
                "test_direct_surface",
                surface.multiply_surface_contact_tangent,
                contact,
                positions,
                240.0,
                [direction, reference, slots, reference_replicas],
            )
            core._surface_launch(
                "test_compact_surface",
                surface.evaluate_and_cache_surface_contact_force,
                contact,
                positions,
                240.0,
                [cached_force, cached_wrench, cache, count],
            )
            wp.launch(
                surface.add_cached_surface_stiffness,
                threads,
                [count, contact.soft_max_count, threads, cache, cached_stiffness],
                device=core.device,
            )
            wp.launch(
                surface.add_cached_surface_preconditioner,
                threads,
                [count, contact.soft_max_count, threads, cache, cached_blocks],
                device=core.device,
            )
            wp.launch(
                surface.multiply_cached_surface_contact_tangent,
                threads,
                [count, contact.soft_max_count, threads, cache, direction, product, slots, replicas],
                device=core.device,
            )

        run()
        active = int(count.numpy()[0])
        self.assertGreater(active, 0)
        self.assertLess(active, initial)
        self.assertGreater(float(np.linalg.norm(reference.numpy())), 0.0)
        self.assertGreater(float(np.linalg.norm(reference_replicas.numpy())), 0.0)
        with wp.ScopedCapture(device=core.device) as captured:
            run()
        for records in (initial, 0, initial):
            with self.subTest(records=records):
                input_count.assign(np.array([records], dtype=np.int32))
                wp.capture_launch(captured.graph)
                self.assertEqual(int(count.numpy()[0]), active if records else 0)
                for reference_array, cached_array in (
                    (reference_force, cached_force),
                    (reference_wrench, cached_wrench),
                    (reference_stiffness, cached_stiffness),
                    (reference_blocks, cached_blocks),
                ):
                    expected_array = reference_array.numpy()
                    scale = max(1.0, float(np.max(np.abs(expected_array))))
                    np.testing.assert_allclose(cached_array.numpy(), expected_array, rtol=2.0e-5, atol=2.0e-6 * scale)
                expected = reference.numpy()
                scale = max(1.0, float(np.max(np.abs(expected))))
                np.testing.assert_allclose(product.numpy(), expected, rtol=2.0e-5, atol=2.0e-6 * scale)
                expected = reference_replicas.numpy().reshape(32, core.count, 3).sum(axis=0)
                actual = replicas.numpy().reshape(32, core.count, 3).sum(axis=0)
                scale = max(1.0, float(np.max(np.abs(expected))))
                np.testing.assert_allclose(actual, expected, rtol=2.0e-5, atol=2.0e-6 * scale)


@pytest.mark.parametrize("capture", (False, True))
def test_fused_schedule_matches_reference_order(capture):
    reference_q, reference_body, reference_contacts, reference_launches = _run(True, capture)
    fused_q, fused_body, fused_contacts, fused_launches = _run(False, capture)
    assert reference_contacts > 0 and fused_contacts > 0
    assert np.isfinite(fused_q).all() and np.isfinite(fused_body).all()
    # Each schedule ran its own kernels: the reference never fuses, the default never falls back.
    assert reference_launches.get("fused_update", 0) == 0 and reference_launches["update"] > 0
    assert fused_launches["fused_update"] > 0 and fused_launches["surface_tangent_cached"] > 0
    assert fused_launches.get("surface_tangent", 0) == 0
    # Only the summation order differs, so both trajectories agree far below the 5 mm particle radius.
    np.testing.assert_allclose(fused_q, reference_q, atol=2.0e-5)
    np.testing.assert_allclose(fused_body, reference_body, atol=2.0e-5)


def test_reinitialized_solver_does_not_reuse_released_caches():
    reference_q, reference_body, _, _ = _run(True, False, reinitialize=True)
    fused_q, fused_body, fused_contacts, launches = _run(False, False, reinitialize=True)
    assert fused_contacts > 0 and launches["surface_tangent_cached"] > 0
    np.testing.assert_allclose(fused_q, reference_q, atol=2.0e-5)
    np.testing.assert_allclose(fused_body, reference_body, atol=2.0e-5)


@pytest.mark.parametrize("capture", (False, True))
def test_concurrent_tangent_streams_match_serial_order(capture):
    serial_q, serial_body, serial_contacts, serial_launches = _run(False, capture, tangent_streams=1)
    streams_q, streams_body, streams_contacts, streams_launches = _run(False, capture, tangent_streams=8)
    assert serial_contacts > 0 and streams_contacts > 0
    # Side streams change where the tangent terms run, not which kernels run.
    assert streams_launches == serial_launches
    np.testing.assert_allclose(streams_q, serial_q, atol=2.0e-5)
    np.testing.assert_allclose(streams_body, serial_body, atol=2.0e-5)


@pytest.mark.parametrize("streams", (0, 33))
def test_tangent_streams_out_of_range_is_rejected(streams):
    with pytest.raises(ValueError, match="tangent_streams"):
        _run(False, False, tangent_streams=streams)


@wp.kernel
def _add_ones(product: wp.array[wp.vec3], repeats: int):
    i = wp.tid()
    for _ in range(repeats):
        wp.atomic_add(product, i % product.shape[0], wp.vec3(1.0))


@pytest.mark.parametrize("term", ("self_diagonal", "granular_contacts"))
def test_tangent_terms_keep_concurrent_additions(term):
    # With tangent_streams > 1 a term may run while other terms atomic_add into the same rows; a read-modify-write
    # of the product would drop those additions. Both terms below contribute zero, so every row must keep all of them.
    from newton._src.solvers.coupled_high_accuracy.core.kernels import granular, self_collision

    device = wp.get_device("cuda:0")
    rows, repeats, terms = 1 << 16, 4, 8
    product = wp.zeros(rows, dtype=wp.vec3, device=device)
    if term == "self_diagonal":
        kernel = self_collision.multiply_hessian_diagonal
        inputs = [wp.zeros(rows, dtype=wp.mat33, device=device), wp.zeros(rows, dtype=wp.vec3, device=device)]
    else:
        kernel = granular.multiply_contacts
        view = granular.GranularView()
        view.ids = wp.array(np.arange(rows, dtype=np.int32), device=device)
        view.counts = wp.zeros(rows, dtype=wp.int32, device=device)
        view.count = rows
        inputs = [view, wp.zeros(rows, dtype=wp.vec3, device=device)]
    main, side = wp.get_stream(device), wp.Stream(device)
    with wp.ScopedCapture(device=device) as capture:
        product.zero_()
        side.wait_event(main.record_event())
        with wp.ScopedStream(side, sync_enter=False):
            wp.launch(_add_ones, dim=terms * rows, inputs=[product, repeats], device=device)
        for _ in range(terms):
            wp.launch(kernel, dim=rows, inputs=[*inputs, product], device=device)
        main.wait_stream(side)
    for _ in range(10):
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(product.numpy(), terms * repeats)
