"""Terminal frames stay within viewport and restore it after interruptions."""
import io
import unittest
from unittest.mock import patch, Mock, mock_open

from src.utils.live_screen import fit_line, frame, live_screen, terminal_size


class LiveScreenTests(unittest.TestCase):
    def test_frame_fits_both_dimensions_without_wrapping(self):
        output = frame('\n'.join(['x' * 400] * 40), 80, 24)
        self.assertTrue(output.startswith('\033[H\033[2J'))
        lines = output.removeprefix('\033[H\033[2J').split('\r\n')
        self.assertEqual(len(lines), 23)
        self.assertTrue(all(len(line) <= 79 for line in lines))
        self.assertIn('Window too short', lines[-1])
        self.assertEqual(fit_line('中ab', 3), '中a')

    def test_repeated_refresh_uses_alternate_screen_without_appending_frames(self):
        output = io.StringIO()  # Non-TTY wrapper must still refresh in live mode.
        with live_screen(output, True) as render:
            render('first')
            render('second')
        text = output.getvalue()
        self.assertEqual(text.count('\033[?1049h'), 1)
        self.assertEqual(text.count('\033[H\033[2J'), 2)
        self.assertTrue(text.endswith('\033[?25h\033[?1049l'))
        self.assertNotIn('first\nsecond', text)

    def test_interrupt_restores_cursor_and_original_screen(self):
        output = io.StringIO()
        with self.assertRaises(KeyboardInterrupt):
            with live_screen(output, True) as render:
                render('active')
                raise KeyboardInterrupt
        self.assertTrue(output.getvalue().endswith('\033[?25h\033[?1049l'))

    def test_append_and_once_remain_plain_text(self):
        output = io.StringIO()
        with live_screen(output, False) as render:
            render('first')
            render('second')
        self.assertEqual(output.getvalue(), 'first\nsecond\n')

    def test_wrapped_stdout_uses_actual_controlling_terminal_size(self):
        import os
        wrapped = Mock()
        wrapped.fileno.return_value = 42
        with patch('src.utils.live_screen.os.get_terminal_size',
                   side_effect=[OSError('not tty'), os.terminal_size((80, 24))]), \
                patch('builtins.open', mock_open()) as tty_open:
            self.assertEqual(terminal_size(wrapped), os.terminal_size((80, 24)))
            tty_open.assert_called_once_with('/dev/tty', 'rb')

    def test_cli_live_default_and_opt_out(self):
        from scripts import monitor_runs
        for flags, live in (([], True), (['--no-clear'], False), (['--once'], False)):
            output = io.StringIO()
            with patch('sys.argv', ['monitor', *flags]), patch('sys.stdout', output), \
                    patch.object(monitor_runs, 'snapshot', return_value='STATUS'), \
                    patch.object(monitor_runs.time, 'sleep', side_effect=KeyboardInterrupt):
                monitor_runs.main()
            self.assertEqual('\033[?1049h' in output.getvalue(), live)
