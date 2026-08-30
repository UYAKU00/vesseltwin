import json

import numpy as np
import SimpleITK as sitk

from medflow.centerline import extract_centerline


def test_centerline_extracts_a_rooted_bifurcation(tmp_path):
    mask = np.zeros((64, 64, 64), dtype=np.uint8)
    points = []
    for z in range(8, 40):
        points.append((z, 32, 32))
    for step in range(1, 20):
        points.append((39 + step, 32, 32 - step))
        points.append((39 + step, 32, 32 + step))
    zz, yy, xx = np.ogrid[:64, :64, :64]
    for z, y, x in points:
        mask[(zz - z) ** 2 + (yy - y) ** 2 + (xx - x) ** 2 <= 3**2] = 1
    image = sitk.GetImageFromArray(mask)
    image.SetSpacing((0.8, 0.8, 1.0))
    mask_path = tmp_path / "mask.nii.gz"
    sitk.WriteImage(image, str(mask_path))

    result = extract_centerline(mask_path, tmp_path / "centerline", minimum_branch_length_mm=3.0)
    assert result["quality"]["tree_branches"] >= 3
    assert result["root_node"] in {node["id"] for node in result["nodes"]}
    assert (tmp_path / "centerline" / "centerline.vtk").exists()
    persisted = json.loads((tmp_path / "centerline" / "centerline_network.json").read_text())
    assert persisted["format_version"] == 1
