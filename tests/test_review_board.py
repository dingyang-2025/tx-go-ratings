import unittest
from review_board import playback

class ReplayTests(unittest.TestCase):
    def test_setup_capture_pass_and_orientation(self):
        frames,issue=playback("(;SZ[9]AB[ba]AW[aa];B[ab];W[])")
        self.assertIsNone(issue)
        self.assertEqual(frames[0]["stones"][0][:2],"wb")
        self.assertEqual(frames[1]["stones"][0][:2],".b")
        self.assertEqual(frames[1]["move"],"A8")
        self.assertEqual(frames[1]["last"],[0,1])
        self.assertEqual(frames[2]["stones"],frames[1]["stones"])
        self.assertIsNone(frames[2]["last"])
    def test_simple_ko_stops_before_recapture(self):
        text="(;SZ[9]AB[bc][cb][dc]AW[cc][bd][dd][ce];B[cd];W[cc])"
        frames,issue=playback(text)
        self.assertEqual(len(frames),2)
        self.assertIn("第 2 手",issue)
    def test_occupied_point_preserves_previous_frame(self):
        frames,issue=playback("(;SZ[13];B[jd];W[jd])")
        self.assertEqual(frames[-1]["move"],"K10")
        self.assertIn("第 2 手",issue)
