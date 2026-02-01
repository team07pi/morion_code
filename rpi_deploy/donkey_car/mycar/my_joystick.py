"""
Xbox 360 Controller for Donkey Car
Custom joystick mapping for Microsoft X-Box 360 pad
"""

from donkeycar.parts.controller import Joystick, JoystickController


class Xbox360Joystick(Joystick):
    """
    Xbox 360 pad axis mapping (from jstest):
    - Axis 0: left_stick_horz (left/right)
    - Axis 1: left_stick_vert (up/down) 
    - Axis 2: left_trigger
    - Axis 3: right_stick_horz (left/right)
    - Axis 4: right_stick_vert (up/down)
    - Axis 5: right_trigger
    - Axis 6: dpad_horiz
    - Axis 7: dpad_vert
    """
    def __init__(self, *args, **kwargs):
        super(Xbox360Joystick, self).__init__(*args, **kwargs)

        self.axis_names = {
            0x00: 'left_stick_horz',
            0x01: 'left_stick_vert',
            0x02: 'left_trigger',
            0x03: 'right_stick_horz',
            0x04: 'right_stick_vert',
            0x05: 'right_trigger',
            0x06: 'dpad_horiz',
            0x07: 'dpad_vert',
        }

        self.button_names = {
            0x130: 'a_button',
            0x131: 'b_button',
            0x133: 'x_button',
            0x134: 'y_button',
            0x13a: 'back_button',
            0x13b: 'start_button',
            0x13c: 'xbox_button',
            0x136: 'left_shoulder',
            0x137: 'right_shoulder',
            0x13d: 'left_stick_button',
            0x13e: 'right_stick_button',
        }


class MyJoystickController(JoystickController):
    """
    Xbox 360 Controller mapping:
    - Left stick horizontal: Steering
    - Right stick vertical: Throttle
    """
    def __init__(self, *args, **kwargs):
        super(MyJoystickController, self).__init__(*args, **kwargs)

    def init_js(self):
        try:
            self.js = Xbox360Joystick(self.dev_fn)
            self.js.init()
        except FileNotFoundError:
            print(f"{self.dev_fn} not found.")
            self.js = None
        return self.js is not None

    def init_trigger_maps(self):
        """
        Map buttons and axes to functions
        """
        self.button_down_trigger_map = {
            'a_button': self.toggle_mode,
            'b_button': self.toggle_manual_recording,
            'x_button': self.erase_last_N_records,
            'y_button': self.emergency_stop,
            'right_shoulder': self.increase_max_throttle,
            'left_shoulder': self.decrease_max_throttle,
            'start_button': self.toggle_constant_throttle,
        }

        self.axis_trigger_map = {
            'left_stick_horz': self.set_steering,
            'right_stick_vert': self.set_throttle,
        }

    def set_throttle(self, axis_val):
        super().set_throttle(axis_val)
