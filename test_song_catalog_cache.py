import csv
import gzip
import json
import re
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import song_catalog


class SongCatalogCacheTests(unittest.TestCase):
    def test_artist_display_names_are_chinese_and_keep_original_aliases(self):
        cases = {
            'Liu Ruo Ying': '刘若英',
            'JJ Lin 林俊杰': '林俊杰',
            'Jay Chou 周杰伦': '周杰伦',
            'G.E.M.邓紫棋': '邓紫棋',
            'Deng Zi Qi': '邓紫棋',
            'Taylor Swift': 'Taylor Swift',
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(song_catalog.normalize_display_singer(source), expected)
        rows = song_catalog._rows([
            ['编号', '歌名', '歌手'],
            ['001', '后来', 'Liu Ruo Ying'],
            ['002', '江南', 'JJ Lin 林俊杰'],
        ])
        self.assertEqual([row['singer_name'] for row in rows], ['刘若英', '林俊杰'])
        self.assertEqual(song_catalog.singer_names(rows[0]), ['刘若英', 'Liu Ruo Ying'])
        self.assertEqual(song_catalog.singer_names(rows[1]), ['林俊杰', 'JJ Lin 林俊杰'])

    def test_bundled_catalog_has_no_mixed_display_singers(self):
        rows = song_catalog._load_json_catalog(song_catalog._BUNDLED_CATALOG)
        mixed = [row['singer_name'] for row in rows
                 if re.search(r'[\u3400-\u9fff]', row['singer_name'])
                 and re.search(r'[A-Za-z]', row['singer_name'])]
        self.assertEqual(mixed, [])

    def test_superscript_digits_are_removed_anywhere_but_normal_digits_remain(self):
        rows = song_catalog._rows([['编号', '歌名', '歌手'],
            ['001', '朋友¹ （MTV）', '甲'], ['002', '¹朋²友³(MTV)', '乙'],
            ['003', '伤心1999(MTV)', '丙'], ['004', '第1次', '丁']])
        self.assertEqual([r['song_name'] for r in rows], ['朋友 （MTV）', '朋友(MTV)', '伤心1999(MTV)', '第1次'])
        self.assertEqual(song_catalog.display_song_name('朋友¹ （MTV）'), '朋友')
        self.assertEqual(song_catalog.display_song_name('¹朋友'), '朋友')

    def test_bundled_catalog_loads_and_matches_by_number(self):
        rows = song_catalog._load_json_catalog(song_catalog._BUNDLED_CATALOG)
        self.assertEqual(len(rows), 38130)
        self.assertTrue(all({'song_no', 'song_name', 'singer_name'} <= set(row) for row in rows[:20]))
        self.assertEqual([r['song_no'] for r in rows[:3]], ['60000114', '60000145', '60000543'])
        self.assertEqual([r['click_time'] for r in rows[:3]], [408567, 310980, 299834])
        self.assertEqual([r['click_time'] for r in rows], sorted((r['click_time'] for r in rows), reverse=True))

    def test_numeric_popularity_sort_is_stable_and_missing_follows_zero(self):
        rows = song_catalog._rows([
            ['编号', '歌名', '歌手', '点播次数'],
            ['A', 'A', '甲', '9'], ['B', 'B', '甲', '100'], ['C', 'C', '甲', '100'],
            ['D', 'D', '甲', '1,000'], ['E', 'E', '甲', ''], ['F', 'F', '甲', 0]])
        self.assertEqual([r['song_no'] for r in rows], ['D', 'B', 'C', 'A', 'F', 'E'])
        self.assertEqual(rows[-2]['click_time'], 0)
        self.assertNotIn('click_time', rows[-1])
        for invalid in ('NaN', 'Infinity', '-1', '1.2', 'not a number'):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, '点播次数'):
                song_catalog._rows([['编号', '歌名', '歌手', 'click_time'], ['A', 'A', '甲', invalid]])

    def test_legacy_full_catalog_cannot_override_new_builtin(self):
        with tempfile.TemporaryDirectory() as folder:
            legacy = Path(folder) / 'song_catalog.json.gz'
            with gzip.open(legacy, 'wt', encoding='utf-8') as stream:
                json.dump([dict(song_no='OLD', song_name='旧库', singer_name='甲')], stream)
            current = Path(folder) / song_catalog._USER_CATALOG.name
            self.assertNotEqual(current, legacy)
            with patch.object(song_catalog, '_USER_CATALOG', current), patch.object(song_catalog, '_DEFAULT_ROWS', None):
                rows = song_catalog.read_catalog()
                self.assertEqual(len(rows), 38130)
                self.assertEqual(rows[0]['song_no'], '60000114')
            self.assertTrue(legacy.is_file())

    def test_update_retains_counts_and_reorders_new_values_after_reload(self):
        initial = [dict(song_no='A', song_name='A', singer_name='甲', click_time=100),
                   dict(song_no='B', song_name='B', singer_name='乙', click_time=50)]
        with tempfile.TemporaryDirectory() as folder, patch.object(song_catalog, '_DEFAULT_ROWS', initial), \
                patch.object(song_catalog, '_USER_CATALOG', Path(folder)/'catalog.json.gz'):
            sheet = Path(folder)/'delta.csv'
            sheet.write_text('编号,歌名,歌手\nA,A新版,甲\n', encoding='utf-8')
            song_catalog.update_catalog(sheet)
            self.assertEqual(song_catalog.read_catalog()[0]['click_time'], 100)
            ranked = Path(folder)/'ranked.csv'
            ranked.write_text('编号,歌名,歌手,click_time\nB,B,乙,200\nC,C,丙,9\n', encoding='utf-8')
            song_catalog.update_catalog(ranked)
            song_catalog._DEFAULT_ROWS = None
            rows = song_catalog.read_catalog()
            self.assertEqual([r['song_no'] for r in rows], ['B', 'A', 'C'])
            self.assertEqual([r['click_time'] for r in rows], [200, 100, 9])

    def test_import_preserves_multiple_singers_and_optional_alias_column(self):
        with tempfile.TemporaryDirectory() as folder:
            sheet = Path(folder) / 'songs.csv'
            sheet.write_text('song_no,song_name,singer_name,singer_aliases\n'
                             'YN10020,Hanya Rindu,Andmesh Kamaleng,Andmesh\n'
                             'YN10079,Dekat di Hati,"Ran For Your Life,Guest",RAN\n', encoding='utf-8')
            rows = song_catalog.read_catalog(sheet)
            self.assertEqual(song_catalog.singer_names(rows[0]), ['Andmesh Kamaleng', 'Andmesh'])
            self.assertEqual(song_catalog.singer_names(rows[1]), ['Ran For Your Life', 'Guest', 'RAN'])
            self.assertIs(song_catalog.match_song(rows, 'RAN Dekat di Hati.mp4'), rows[1])

    def test_yn_filename_matches_catalog_row(self):
        rows = [{'song_no': 'YN10063', 'song_name': 'Ku Tak Bisa (Official MV)', 'singer_name': 'Slank'}]
        self.assertEqual(song_catalog.match_song(rows, r'D:\MV\YN10063.mp4'), rows[0])
        self.assertEqual(song_catalog.match_song(rows, r'D:\MV\YN10063_before_channel_fix.mp4'), rows[0])

    def test_incremental_update_merges_new_and_changed_rows(self):
        original = song_catalog._DEFAULT_ROWS
        original_user_path = song_catalog._USER_CATALOG
        try:
            song_catalog._DEFAULT_ROWS = [
                {'song_no': 'TEST001', 'song_name': '旧歌', 'singer_name': '甲'},
                {'song_no': 'KEEP001', 'song_name': '保留歌', 'singer_name': '丁'},
            ]
            with tempfile.TemporaryDirectory() as folder:
                song_catalog._USER_CATALOG = Path(folder) / 'catalog.json.gz'
                sheet = Path(folder) / 'delta.csv'
                with sheet.open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('song_no', 'song_name', 'singer_name'))
                    writer.writerow(('TEST001', '新歌', '乙'))
                    writer.writerow(('TEST002', '新增歌', '丙'))
                result = song_catalog.update_catalog(sheet)
                self.assertEqual((result['added'], result['changed']), (1, 1))
                self.assertEqual(song_catalog._DEFAULT_ROWS[-1]['song_no'], 'TEST002')
                self.assertEqual(result['total'], 3)
                song_catalog._DEFAULT_ROWS = None
                self.assertEqual(song_catalog.read_catalog()[1]['song_no'], 'KEEP001')
                repeated = song_catalog.update_catalog(sheet)
                self.assertEqual((repeated['added'], repeated['changed'], repeated['total']), (0, 0, 3))
        finally:
            song_catalog._DEFAULT_ROWS = original
            song_catalog._USER_CATALOG = original_user_path


if __name__ == '__main__':
    unittest.main()
