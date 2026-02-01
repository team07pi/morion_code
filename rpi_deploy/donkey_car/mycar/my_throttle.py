"""
Custom PWMThrottle with ESC reverse double-tap support
"""
import time
import donkeycar as dk
from donkeycar import utils


class PWMThrottleWithReverse:
    """
    PWMThrottle that supports ESC double-tap for reverse.
    Many ESCs require: reverse -> neutral -> reverse to actually go in reverse.
    """
    MIN_THROTTLE = -1
    MAX_THROTTLE = 1

    def __init__(self, controller, max_pulse, min_pulse, zero_pulse):
        if controller is None:
            raise ValueError("PWMThrottle requires a set_pulse controller")
        
        self.controller = controller
        self.max_pulse = max_pulse
        self.min_pulse = min_pulse
        self.zero_pulse = zero_pulse
        self.pulse = zero_pulse
        self.last_throttle = 0
        self.reverse_activated = False
        self.need_double_tap = False
        self.running = True

        # ESC initialization
        print("Init ESC with reverse support")
        self.controller.set_pulse(self.max_pulse)
        time.sleep(0.01)
        self.controller.set_pulse(self.min_pulse)
        time.sleep(0.01)
        self.controller.set_pulse(self.zero_pulse)
        time.sleep(1)
        print('PWM Throttle with reverse created')

    def _do_double_tap(self):
        """Perform double-tap sequence"""
        self.controller.set_pulse(self.min_pulse)  # Reverse
        time.sleep(0.1)
        self.controller.set_pulse(self.zero_pulse)  # Neutral
        time.sleep(0.1)
        self.reverse_activated = True
        self.need_double_tap = False

    def run_threaded(self, throttle):
        throttle = utils.clamp(throttle, self.MIN_THROTTLE, self.MAX_THROTTLE)
        
        if throttle > 0:
            # Forward
            self.pulse = dk.utils.map_range(throttle, 0, self.MAX_THROTTLE,
                                            self.zero_pulse, self.max_pulse)
            self.reverse_activated = False
        elif throttle < 0:
            # Reverse - need double tap if coming from forward/stopped
            if not self.reverse_activated and self.last_throttle >= 0:
                self.need_double_tap = True
            
            # Calculate reverse pulse
            self.pulse = dk.utils.map_range(throttle, self.MIN_THROTTLE, 0,
                                            self.min_pulse, self.zero_pulse)
        else:
            # Stopped
            self.pulse = self.zero_pulse
            self.reverse_activated = False
        
        self.last_throttle = throttle

    def run(self, throttle):
        self.run_threaded(throttle)
        if self.need_double_tap:
            self._do_double_tap()
        self.controller.set_pulse(self.pulse)

    def update(self):
        while self.running:
            if self.need_double_tap:
                self._do_double_tap()
            self.controller.set_pulse(self.pulse)

    def shutdown(self):
        self.run(0)
        self.running = False
