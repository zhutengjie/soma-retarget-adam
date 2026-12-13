"""Robot feedback replaces the live converter's static XML terrain query."""

import unittest
from types import SimpleNamespace

from app.optitrack_converter import _apply_terrain_options


def _options(**overrides):
    options = dict(terrain_socket=None, no_terrain_adaptation=False, motion_yaw=None, motion_origin=None)
    options.update(overrides)
    return SimpleNamespace(**options)


class OptiTrackTerrainOptionsTests(unittest.TestCase):
    def test_original_command_keeps_capture_coordinates_and_terrain_disabled(self):
        config = {"retarget_source": "optitrack", "viewer_robot_offset": [1, 0, 0]}
        result = _apply_terrain_options(config, _options())
        self.assertEqual(result, config)
        self.assertNotIn("realtime_motion", result)
        self.assertNotIn("terrain", result)

    def test_socket_flag_enables_feedback_with_continuous_reference_alignment(self):
        config = {"robot_terrain": {"enabled": False, "socket": "old.sock"}}
        result = _apply_terrain_options(config, _options(terrain_socket="robot.sock"))
        self.assertTrue(result["robot_terrain"]["enabled"])
        self.assertEqual(result["robot_terrain"]["socket"], "robot.sock")
        self.assertEqual(result["realtime_motion"], {
            "yaw_degrees": 0.0, "origin": [0.0, 0.0, 0.0], "recenter_xy": True,
        })
        self.assertFalse(config["robot_terrain"]["enabled"])
        self.assertEqual(config["robot_terrain"]["socket"], "old.sock")

    def test_scene_overrides_preserve_explicit_capture_alignment(self):
        config = {
            "robot_terrain": {"enabled": True, "socket": "robot.sock"},
            "realtime_motion": {"recenter_xy": False, "yaw_degrees": 15.0, "origin": [1, 2, 0]},
        }
        result = _apply_terrain_options(config, _options(motion_yaw=-90.0, motion_origin=[0, 1, 0.2]))
        self.assertFalse(result["realtime_motion"]["recenter_xy"])
        self.assertEqual(result["realtime_motion"]["yaw_degrees"], -90.0)
        self.assertEqual(result["realtime_motion"]["origin"], [0, 1, 0.2])
        self.assertEqual(config["realtime_motion"]["yaw_degrees"], 15.0)

    def test_static_xml_config_is_rejected_in_live_mode(self):
        with self.assertRaisesRegex(ValueError, "robot_terrain"):
            _apply_terrain_options({"terrain": {"xml_path": "scene.xml"}}, _options())

    def test_disable_flag_leaves_feedback_settings_available_for_next_run(self):
        config = {"robot_terrain": {"enabled": True, "socket": "robot.sock"}}
        result = _apply_terrain_options(config, _options(no_terrain_adaptation=True))
        self.assertFalse(result["robot_terrain"]["enabled"])
        self.assertEqual(result["robot_terrain"]["socket"], "robot.sock")
        self.assertTrue(config["robot_terrain"]["enabled"])


if __name__ == "__main__":
    unittest.main()
