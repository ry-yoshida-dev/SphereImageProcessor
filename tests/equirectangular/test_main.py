from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from rotation import RotationMatrix, RotationVector

from sphere_image.equirectangular import EquirectangularProcessorParameters
from sphere_image.equirectangular.__main__ import main


class TestMain:
    """Tests for the command-line entry point of sphere_image.equirectangular."""

    def test_writes_view_rotated_by_given_angles(
        self,
        sample_equirectangular_image: np.ndarray,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The written image must be the view turned by the yaw, pitch and roll options."""
        input_path = tmp_path / "input.png"
        output_path = tmp_path / "output.png"
        assert cv2.imwrite(str(input_path), sample_equirectangular_image)
        monkeypatch.setattr(
            "sys.argv",
            [
                "equirectangular",
                "--input",
                str(input_path),
                "--output",
                str(output_path),
                "--yaw-deg=20",
                "--pitch-deg=30",
                "--roll-deg=10",
            ],
        )

        main()

        yaw, pitch, roll = (
            RotationMatrix.from_rotation(RotationVector(value=np.deg2rad(degrees)))
            for degrees in ([0.0, 0.0, 20.0], [0.0, -30.0, 0.0], [-10.0, 0.0, 0.0])
        )
        processor = EquirectangularProcessorParameters().build_processor(
            image=sample_equirectangular_image
        )
        expected_image = processor.run_pipeline(rotation_matrix=yaw @ pitch @ roll)
        np.testing.assert_array_equal(cv2.imread(str(output_path)), expected_image)
