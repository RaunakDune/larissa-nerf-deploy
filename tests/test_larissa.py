"""Unit tests for Project Larissa core geometry, 3DGS rasterizer, and change detection."""
from __future__ import annotations

import math
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

from larissa.detect import (
    _true_nanmedian,
    calibrate_threshold,
    detect,
    difference_map,
    exact_quantile,
)
from larissa.gaussians import GaussianModel, init_from_views, render, sh_to_rgb
from larissa.scene import (
    MATERIALS,
    build_satellite,
    inspection_cameras,
    look_at,
    render_scene,
)
from ablation_reference import warp_to


class TestRasterizerAndSH(unittest.TestCase):
    def test_sh_degree3_orthonormality(self):
        """Degree 0..3 SH basis functions must be orthonormal on S^2."""
        N = 8000
        i = torch.arange(N, dtype=torch.float64)
        z = 1.0 - 2.0 * (i + 0.5) / N
        r = torch.sqrt((1.0 - z * z).clamp(min=0))
        th = math.pi * (3.0 - math.sqrt(5.0)) * i
        dirs = torch.stack([r * torch.cos(th), r * torch.sin(th), z], 1).float()
        B = []
        for b in range(16):
            sh = torch.zeros(N, 16, 1)
            sh[:, b, 0] = 1e-2
            B.append((sh_to_rgb(sh, dirs)[:, 0] - 0.5) * 1e2)
        B = torch.stack(B, 1)
        G = (B.T @ B) * (4.0 * math.pi / N)
        self.assertLess((G - torch.eye(16)).abs().max().item(), 1e-3)

    def test_sh_backward_compatibility(self):
        """Degree-1 and degree-3 SH agree when higher-order terms are zero."""
        torch.manual_seed(0)
        dirs = torch.randn(32, 3)
        dirs = dirs / dirs.norm(dim=1, keepdim=True)
        sh1 = torch.randn(32, 4, 3) * 0.2
        sh3 = torch.zeros(32, 16, 3)
        sh3[:, :4] = sh1
        self.assertLess((sh_to_rgb(sh1, dirs) - sh_to_rgb(sh3, dirs)).abs().max().item(), 1e-6)

    def test_tile_rasterizer_matches_brute_force_forward_and_backward(self):
        """Tile rasterizer must match independent first-principles EWA in RGB, depth, alpha, and gradients."""
        torch.manual_seed(42)
        N, H, W = 32, 24, 24
        cam = look_at((4.0, 3.0, 2.0), W=W, H=H)
        means = (torch.randn(N, 3) * 0.6).requires_grad_(True)
        log_scales = (torch.randn(N, 3) * 0.3 - 2.5).requires_grad_(True)
        quats = (torch.randn(N, 4) + torch.tensor([1.0, 0.0, 0.0, 0.0])).requires_grad_(True)
        opac = (torch.randn(N) * 0.8).requires_grad_(True)
        sh = (torch.randn(N, 16, 3) * 0.2).requires_grad_(True)
        comp = torch.ones(N, dtype=torch.long)

        out = render(GaussianModel(means, log_scales, quats, opac, sh, comp), cam, tile=16)

        # Independent brute-force reference
        mb = means.detach().clone().requires_grad_(True)
        sb = log_scales.detach().clone().requires_grad_(True)
        qb = quats.detach().clone().requires_grad_(True)
        ob = opac.detach().clone().requires_grad_(True)
        shb = sh.detach().clone().requires_grad_(True)

        pc = (cam.R @ mb.T).T + cam.t
        order = torch.argsort(pc[:, 2].detach())
        pc_s = pc[order]
        u_s = cam.fx * pc_s[:, 0] / pc_s[:, 2] + cam.cx
        v_s = cam.fy * pc_s[:, 1] / pc_s[:, 2] + cam.cy
        q = qb[order]
        q = q / q.norm(dim=1, keepdim=True)
        w_, x_, y_, z_ = q.unbind(1)
        Rg = torch.stack([
            torch.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - w_ * z_), 2 * (x_ * z_ + w_ * y_)], -1),
            torch.stack([2 * (x_ * y_ + w_ * z_), 1 - 2 * (x_ * x_ + z_ * z_), 2 * (y_ * z_ - w_ * x_)], -1),
            torch.stack([2 * (x_ * z_ - w_ * y_), 2 * (y_ * z_ + w_ * x_), 1 - 2 * (x_ * x_ + y_ * y_)], -1),
        ], 1)
        S_mat = torch.diag_embed(torch.exp(sb[order]))
        Sigma3 = Rg @ S_mat @ S_mat.transpose(1, 2) @ Rg.transpose(1, 2)
        Sigma_c = cam.R @ Sigma3 @ cam.R.T
        J = torch.zeros(N, 2, 3)
        J[:, 0, 0] = cam.fx / pc_s[:, 2]
        J[:, 0, 2] = -cam.fx * pc_s[:, 0] / (pc_s[:, 2] ** 2)
        J[:, 1, 1] = cam.fy / pc_s[:, 2]
        J[:, 1, 2] = -cam.fy * pc_s[:, 1] / (pc_s[:, 2] ** 2)
        Sigma2_inv = torch.linalg.inv(J @ Sigma_c @ J.transpose(1, 2) + 0.3 * torch.eye(2)[None])

        dirs_b = mb[order] - cam.center
        dirs_b = dirs_b / dirs_b.norm(dim=1, keepdim=True)
        cols_b = sh_to_rgb(shb[order], dirs_b)
        op_s = torch.sigmoid(ob[order])

        ys, xs = torch.meshgrid(torch.arange(H) + 0.5, torch.arange(W) + 0.5, indexing="ij")
        delta = torch.stack([xs[..., None] - u_s[None, None, :], ys[..., None] - v_s[None, None, :]], -1)
        quad = torch.einsum("hwni,nij,hwnj->hwn", delta, Sigma2_inv, delta)
        alpha = (op_s[None, None, :] * torch.exp(-0.5 * quad)).clamp(max=0.99)
        alpha = alpha * (alpha > 1.0 / 255.0).float()

        T = torch.ones(H, W)
        rgb_b = torch.zeros(H, W, 3)
        depth_num_b = torch.zeros(H, W)
        acc_b = torch.zeros(H, W)
        for i in range(N):
            wi = alpha[:, :, i] * T
            rgb_b = rgb_b + wi[:, :, None] * cols_b[i]
            depth_num_b = depth_num_b + wi * pc_s[i, 2]
            acc_b = acc_b + wi
            T = T * (1.0 - alpha[:, :, i])
        depth_b = depth_num_b / acc_b.clamp(min=1e-6)

        self.assertLess((out["rgb"] - rgb_b).abs().max().item(), 1e-5)
        self.assertLess((out["depth"] - depth_b).abs().max().item(), 1e-5)
        self.assertLess((out["alpha"] - acc_b).abs().max().item(), 1e-5)

        out["rgb"].pow(2).mean().backward()
        rgb_b.pow(2).mean().backward()
        for pt, pb in ((means, mb), (log_scales, sb), (quats, qb), (opac, ob), (sh, shb)):
            rel = (pt.grad - pb.grad).abs().max().item() / max(pb.grad.abs().max().item(), 1e-12)
            self.assertLess(rel, 1e-5)


class TestDetectFixes(unittest.TestCase):
    def test_exact_quantile_deterministic_and_accurate(self):
        """exact_quantile must match torch.quantile without mutating RNG state."""
        torch.manual_seed(7)
        v = torch.rand(50_000)
        state_before = torch.get_rng_state()
        q1 = exact_quantile(v, 0.995)
        state_after = torch.get_rng_state()
        self.assertTrue(torch.equal(state_before, state_after))
        q_ref = torch.quantile(v, 0.995).item()
        self.assertAlmostEqual(q1, q_ref, places=6)

    def test_true_nanmedian_even_and_odd(self):
        """_true_nanmedian must average the two middle values for even counts (e.g. k=2)."""
        vals = torch.tensor([
            [0.0, 0.5, float("nan"), float("nan")],
            [0.1, 0.2, 0.9, float("nan")],
            [0.0, 0.1, 0.3, 0.8],
        ])
        valid = ~torch.isnan(vals)
        med = _true_nanmedian(torch.nan_to_num(vals, nan=0.0), valid)
        expected = torch.tensor([0.25, 0.20, 0.20])
        self.assertLess((med - expected).abs().max().item(), 1e-6)

    def test_min_votes_rejects_single_camera_artifact(self):
        """With min_votes=2, a Gaussian seen by 2 cameras is not flagged when only 1 camera marks it."""
        cams = [look_at((0.0, 5.0, 0.0), W=64, H=64), look_at((1.0, 5.0, 0.0), W=64, H=64)]
        model = GaussianModel(
            means=torch.tensor([[0.0, 0.0, 0.0]]),
            log_scales=torch.tensor([[-2.5, -2.5, -2.5]]),
            quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            opacity_logit=torch.tensor([3.0]),
            sh=torch.zeros(1, 4, 3),
            comp=torch.tensor([1], dtype=torch.long),
        )
        with torch.no_grad():
            r0 = render(model, cams[0])["rgb"].clamp(0, 1)
            r1 = render(model, cams[1])["rgb"].clamp(0, 1)
        # Corrupt ONLY camera 0 heavily
        obs = [torch.ones_like(r0), r1]
        d_mv1 = detect(model, obs, cams, tau=0.04, min_views=2, min_votes=1, vote_thresh=0.5)
        d_mv2 = detect(model, obs, cams, tau=0.04, min_views=2, min_votes=2, vote_thresh=0.5)
        self.assertEqual(int(d_mv1.flagged.sum()), 1)
        self.assertEqual(int(d_mv2.flagged.sum()), 0)

    def test_floor_pixel_indexing_alignment(self):
        """A point at pixel (j+0.5, i+0.5) must index back to pixel (j, i) under floor indexing."""
        cam = look_at((0.0, 5.0, 0.0), W=32, H=32)
        # Back-project exact center of pixel (x=11, y=13) -> continuous (11.5, 13.5)
        z = 5.0
        pc = torch.tensor([[(11.5 - cam.cx) / cam.fx * z, (13.5 - cam.cy) / cam.fy * z, z]])
        pw = (pc - cam.t) @ cam.R
        model = GaussianModel(
            means=pw,
            log_scales=torch.tensor([[-3.0, -3.0, -3.0]]),
            quats=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            opacity_logit=torch.tensor([4.0]),
            sh=torch.zeros(1, 4, 3),
            comp=torch.tensor([1], dtype=torch.long),
        )
        with torch.no_grad():
            out = render(model, cam)
        self.assertAlmostEqual(float(out["u"][0]), 11.5, places=4)
        self.assertAlmostEqual(float(out["v"][0]), 13.5, places=4)
        self.assertEqual(int(torch.floor(out["u"][0]).long()), 11)
        self.assertEqual(int(torch.floor(out["v"][0]).long()), 13)
        # Note why round() was wrong: banker's rounding maps 11.5 -> 12, 13.5 -> 14!
        self.assertEqual(int(out["u"][0].round().long()), 12)


class TestSceneAndHomography(unittest.TestCase):
    def test_specular_scale_zero_removes_highlights(self):
        cam = inspection_cameras(64, 64)[1]
        sc = build_satellite(None, 68.0)
        on = render_scene(sc, cam, supersample=1, specular_scale=1.0)["rgb"]
        off = render_scene(sc, cam, supersample=1, specular_scale=0.0)["rgb"]
        self.assertGreater((on - off).max().item(), 0.01)
        self.assertGreaterEqual((on - off).min().item(), -1e-6)

    def test_center_labels_no_nan(self):
        cam = inspection_cameras(64, 64)[0]
        sc = build_satellite("thruster_missing", 68.0)
        out = render_scene(sc, cam, supersample=2, center_labels=True)
        self.assertFalse(torch.isnan(out["rgb"]).any())
        self.assertEqual(int((out["comp"] == 5).sum()), 0)

    def test_homography_exact_at_origin_plane(self):
        """warp_to must map the world origin (center of plane z=z0) back to image center."""
        c0 = look_at((8.5, 0.0, 0.0), W=64, H=64)
        c1 = look_at((8.5 * math.cos(0.1), 8.5 * math.sin(0.1), 0.0), W=64, H=64)
        img = torch.zeros(64, 64, 3)
        img[31:33, 31:33, :] = 1.0  # bright dot centered at world origin (32.0, 32.0)
        warped = warp_to(img, c0, c1, nearest=False)
        self.assertGreater(float(warped[31:33, 31:33, 0].mean()), 0.8)


if __name__ == "__main__":
    unittest.main()
