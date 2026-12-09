"""Signature and authorization regression tests; never grants production rights."""
import base64
import json
import time
import unittest
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
import software_registration as licensing


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.key = Ed25519PrivateKey.generate()
        self.public = base64.b64encode(self.key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode()
        self.now = int(time.time())
        self.value = dict(product='hvideo-h265', machineCode='machine', nonce='nonce', serverTime=self.now,
                          status='active', expiresAt=0, leaseUntil=self.now+300, customer='测试')

    def signed(self, **changes):
        value = {**self.value, **changes}
        value['signature'] = base64.b64encode(self.key.sign(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode())).decode()
        return value

    def test_authenticity_and_binding(self):
        with patch.object(licensing, 'PUBLIC_KEY', self.public):
            self.assertEqual(licensing.verify_response(self.signed(), 'machine', 'nonce')['status'], 'active')
            for change in [dict(product='hvideo-server'), dict(machineCode='other'), dict(nonce='replay'),
                           dict(serverTime=self.now-500), dict(leaseUntil=self.now+1000), dict(expiresAt=self.now+10)]:
                with self.assertRaises(ValueError):
                    licensing.verify_response(self.signed(**change), 'machine', 'nonce')
            forged=self.signed();forged['customer']='forged'
            with self.assertRaises(Exception):
                licensing.verify_response(forged, 'machine', 'nonce')

    def test_expiry_and_clock_rollback(self):
        with patch.object(licensing,'machine_code',return_value='machine'):
            reg=licensing.Registration('1.1.0')
        reg._deadline=time.monotonic()+300;reg._wall_deadline=time.time()+300
        self.assertTrue(reg.active())
        reg._last_wall=time.time()+60
        self.assertFalse(reg.active())
        reg._deadline=time.monotonic()+300;reg._wall_deadline=time.time()-1
        self.assertFalse(reg.active())

    def test_engine_entry_points_reject_unregistered(self):
        from pathlib import Path
        import rk3566_h265_transcoder as app
        with patch.object(app,'registration') as factory:
            factory.return_value.require.side_effect=RuntimeError('not registered')
            with self.assertRaisesRegex(app.TranscodeError,'not registered'):
                app.watermark_preview_frame(Path('missing'),'', '',None)
            with self.assertRaisesRegex(app.TranscodeError,'not registered'):
                app.remove_watermark_video(Path('missing'),Path('output'),ffmpeg='',ffprobe='',rectangle=None)
            with self.assertRaisesRegex(app.TranscodeError,'not registered'):
                app.transcode_one(Path('missing'),Path('output'),ffmpeg='',ffprobe='',crf=20,preset='fast',audio_mode='copy',audio_bitrate='192k',copy_subtitles=False,overwrite=False,dry_run=False,threads=1)


if __name__=='__main__':
    unittest.main()
