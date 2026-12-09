import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
from firered_lyrics import native_units,group_native_units
from firered_lyrics import merge_chunk_units
from lyrics import LyricsOptions,lyrics_assets,build_ass,LyricProject
from lyrics_worker import repair_reference_opening


class FireRedTests(unittest.TestCase):
    def test_empty_audio_result_retries_short_context_and_records_both_versions(self):
        import numpy as np
        from types import SimpleNamespace
        from firered_lyrics import recognize_firered
        calls=[]
        class FakeModel:
            tokenizer=SimpleNamespace(detokenize=lambda ids,*args:['<sil>','我'][ids[0]],
                                      merge_spm_timestamp=lambda rows:rows)
            @classmethod
            def from_pretrained(cls,*args): return cls()
            def _get_and_fix_timestamp(self,hyp,ids,dur):
                return [(self.tokenizer.detokenize(ids),.2,.5)]
            def transcribe(self,ids,waves):
                calls.append((ids,waves))
                token=1 if len(calls)==3 else 0
                stamps=self._get_and_fix_timestamp({'timestamp':([.26],[.56])},[token],len(waves[0][1])/waves[0][0])
                return [dict(text='我' if token else '',timestamp=stamps,confidence=.95)]
        fake=SimpleNamespace(FireRedAsr2=FakeModel,FireRedAsr2Config=lambda **kw:kw)
        torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None))
        with patch.dict('sys.modules',{'fireredasr2s.fireredasr2':fake,'torch':torch}), \
             patch('firered_lyrics.punctuation_boundaries',return_value=([0],[])):
            data=recognize_firered(dict(source='song.mp4',model_dir='unused',duration=10.),
                np.full(160000,.1,dtype=np.float32),16000,'cpu')
            self.assertEqual(len(calls),3)
            self.assertEqual([len(c[1][0][1])/16000 for c in calls],[10,7,7])
            self.assertEqual(data['cues'][0]['text'],'我')
            self.assertAlmostEqual(data['cues'][0]['start'],3.2)
            chunk=data['lyric_verification']['recognized_audio_chunks'][0]
            self.assertEqual(chunk['result']['text'],'')
            self.assertEqual(len(chunk['retries']),2)
            self.assertEqual(chunk['retries'][1]['result']['timestamp'],[('我',.2,.5)])
            calls.clear()
            with self.assertRaisesRegex(ValueError,'未识别出'):
                recognize_firered(dict(source='song.mp4',model_dir='unused',duration=10.),
                    np.zeros(160000,dtype=np.float32),16000,'cpu')
            self.assertEqual(len(calls),1)

    def test_join_preserves_observed_english_word_separator_and_times(self):
        from copy import deepcopy
        old=[dict(text=t,start=s,end=e,score=.9) for t,s,e in
             [('maybe',0,.3),(' we',.3,.6),(' just',.6,1),(' slow',1,1.4),(' down',1.4,1.8),(' anyone',1.8,2.4)]]
        new=[dict(w) for w in old[3:]]
        new[0]['text']='slow'
        snapshot=deepcopy(new)
        joined=merge_chunk_units(old,new,boundary=1.2)
        self.assertEqual(''.join(w['text'] for w in joined),'maybe we just slow down anyone')
        self.assertEqual(new,snapshot)
        self.assertEqual([(w['start'],w['end']) for w in joined],[(w['start'],w['end']) for w in old])

    def test_join_falls_back_to_core_boundary_when_context_has_no_anchor(self):
        previous = [dict(text=t, start=s, end=e, score=.9)
                    for t, s, e in [('前', 0, 1), ('句', 1, 2), ('尾', 2, 3)]]
        current = [dict(text=t, start=s, end=e, score=.2)
                   for t, s, e in [('误', 2.1, 3.1), ('识', 3.1, 4.1)]]
        diagnostics = []
        joined = merge_chunk_units(previous, current, boundary=3, diagnostics=diagnostics)
        self.assertEqual([u['text'] for u in joined], ['前', '句', '尾', '识'])
        self.assertEqual([(u['start'], u['end']) for u in joined],
                         [(0, 1), (1, 2), (2, 3), (3.1, 4.1)])
        self.assertEqual(diagnostics[0]['method'], 'boundary-fallback')

    def test_join_discards_context_only_tail_without_aborting(self):
        previous = [dict(text='已完成', start=0, end=10, score=.9)]
        current = [dict(text='幻觉', start=8, end=12, score=.1)]
        diagnostics = []
        joined = merge_chunk_units(previous, current, boundary=10, diagnostics=diagnostics)
        self.assertEqual(joined, previous)
        self.assertEqual(diagnostics[0]['method'], 'boundary-fallback-discard-context')

    def test_mixed_phrase_layout_does_not_split_isolated_english_or_change_times(self):
        from firered_lyrics import mixed_phrase_boundaries
        texts=[' maybe',' we',' just',' slow',' downanyone',' but'," you's",' so',' wrong',*'当音乐再次奏响']
        units=[dict(text=t,start=i,end=i+1,score=.9) for i,t in enumerate(texts)]
        bounds=mixed_phrase_boundaries(units,[len(units)-1])
        self.assertEqual(bounds,[8,len(units)-1])
        self.assertEqual([w for c in group_native_units(units,bounds) for w in c['words']],units)
        single=[dict(text=t,start=i,end=i+1) for i,t in enumerate(['让','我','认','识',' love','你'])]
        self.assertEqual(mixed_phrase_boundaries(single,[5]),[5])

    def test_short_windows_cover_audio_and_cut_at_quiet_context(self):
        import numpy as np
        from firered_lyrics import chunk_bounds
        rate=1000
        audio=np.ones(80000,dtype=np.float32)*.1
        audio[9000:9100]=0
        windows=chunk_bounds(audio,rate)
        self.assertEqual(windows[0],(0,9.05))
        self.assertEqual(windows[-1][1],80)
        self.assertEqual([b for _,b in windows[:-1]],[a for a,_ in windows[1:]])
        for start,end in windows:
            self.assertGreater(end,start)
            self.assertLessEqual(end-start,14)
            self.assertLessEqual(min(80,end+2)-max(0,start-2),18)
        self.assertEqual(chunk_bounds(np.zeros(14000),rate),[(0,14)])

    def test_independent_onset_does_not_backfill_previous_tail(self):
        from types import SimpleNamespace
        from firered_lyrics import independent_timestamps
        tokenizer=SimpleNamespace(detokenize=lambda ids,*args:['头','突','然'][ids[0]],
                                  merge_spm_timestamp=lambda rows:rows)
        hyp={'timestamp':([5.8,8.84,9.2],[6.826,9.2,9.96])}
        stamps=independent_timestamps(hyp,[0,1,2],27.55,tokenizer)
        self.assertEqual(stamps,[['头',5.74,6.766],['突',8.78,9.14],['然',9.14,9.9]])
        units=native_units(dict(text='头突然',timestamp=stamps),44.6,27.55)
        cues=group_native_units(units,[0])
        project=LyricProject.from_dict(dict(schema=1,source='song.mp4',duration=72.15,
            language='Chinese',engine='FireRedASR2-AED',timing='firered-independent-vocal',cues=cues))
        ass=build_ass(project,Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn(r'{\K36}突',ass)
        self.assertNotIn(r'{\K237}突',ass)
        self.assertEqual(hyp['timestamp'][0],[5.8,8.84,9.2])

    def test_vocal_pause_removes_long_tail_without_moving_next_onset(self):
        import numpy as np
        from firered_lyrics import refine_vocal_ends
        audio=np.zeros(15000,dtype=np.float32)
        audio[2780:6200]=.1
        audio[13000:14000]=.1
        units=[dict(text='朽',start=2.78,end=12.569,score=.7),
               dict(text='夜',start=13.,end=14.,score=.9)]
        result,audit=refine_vocal_ends(units,audio,1000)
        self.assertAlmostEqual(result[0]['end'],6.24)
        self.assertEqual(result[1],units[1])
        self.assertEqual(units[0]['end'],12.569)
        self.assertEqual(audit[0]['method'],'vocal_pause_estimate')

    def test_real_long_note_and_uncertain_audio_are_not_capped(self):
        import numpy as np
        from firered_lyrics import refine_vocal_ends
        units=[dict(text='朽',start=0.,end=9.789,score=.7)]
        for audio in (np.full(10000,.1), np.zeros(10000),
                      np.concatenate([np.full(3000,.1),np.full(7000,.004)])):
            result,audit=refine_vocal_ends(units,audio,1000)
            self.assertEqual(result,units)
            self.assertEqual(audit[0]['method'],'unresolved')

    def test_decay_uses_later_candidate_but_large_disagreement_is_unresolved(self):
        import numpy as np
        from firered_lyrics import refine_vocal_ends
        units=[dict(text='朽',start=0.,end=9.,score=.7)]
        audio=np.zeros(10000); audio[:3000]=.1; audio[3000:3240]=.004
        result,audit=refine_vocal_ends(units,audio,1000)
        self.assertAlmostEqual(result[0]['end'],3.28)
        self.assertAlmostEqual(result[0]['end'],max(audit[0]['candidates']))
        audio[3000:4000]=.004
        result,audit=refine_vocal_ends(units,audio,1000)
        self.assertEqual(result,units)
        self.assertEqual(audit[0]['method'],'unresolved')

    def test_readable_model_log_preserves_values_without_offsets_or_rounding(self):
        from copy import deepcopy
        from firered_lyrics import model_log_view, project_log_view
        row=dict(text='你 LOVE',timestamp=[['你',4.719123456,8.18],['LOVE',8.18,9.123456789]])
        before=deepcopy(row)
        view=json.loads(json.dumps(model_log_view(row,3,48.1),ensure_ascii=False))
        self.assertEqual(view['time_unit'],'seconds')
        self.assertEqual(view['time_origin'],'chunk_start')
        self.assertEqual(view['chunk_start_seconds'],48.1)
        sentence=view['sentences'][0]
        self.assertEqual(sentence['text'],row['text'])
        self.assertEqual([[w['text'],w['begin_time'],w['end_time']] for w in sentence['words']],row['timestamp'])
        self.assertEqual(row,before)
        units=native_units(row,48.1,10)
        output=project_log_view(group_native_units(units))
        self.assertEqual(output['time_origin'],'video_start')
        self.assertNotEqual(output['stage'],view['stage'])
        self.assertEqual(sentence['begin_time'],4.719123456)
        self.assertEqual(model_log_view(dict(text='',timestamp=[]),1,0)['sentences'][0]['words'],[])

    def test_silence_timestamp_is_ignored_when_model_text_is_empty(self):
        row = dict(text='', confidence=.99, timestamp=[['<sil>', 1.06, 24.525]])
        self.assertEqual(native_units(row, 0, 24.55), [])
        row['text'] = '台'
        row['timestamp'].append(['台', 24.525, 24.9])
        self.assertEqual([unit['text'] for unit in native_units(row, 0, 25)], ['台'])

    def test_unknown_markers_and_adjacent_letter_noise_are_not_lyrics(self):
        row = dict(text='<unk>spk<unk>', confidence=.2,
                   timestamp=[['<unk>', 1, 1.2], ['s', 1.2, 1.4],
                              ['p', 1.4, 1.6], ['k', 1.6, 1.8],
                              ['<unk>', 1.8, 2]])
        self.assertEqual(native_units(row, 0, 3), [])
        self.assertEqual(row['_unknown_noise_audit']['removed_tokens'],
                         ['<unk>', 's', 'p', 'k', '<unk>'])

        valid = dict(text='speak', confidence=.9,
                     timestamp=[['speak', 1, 2]])
        self.assertEqual([unit['text'] for unit in native_units(valid, 0, 3)], ['speak'])

    def test_backend_uses_official_times_and_preserves_model_units_to_ass(self):
        import numpy as np
        from types import SimpleNamespace
        from firered_lyrics import recognize_firered
        official=[('台北',.1,.8),('happy',1.,1.5),('-',1.5,1.6),('i',1.6,1.8),('ng',1.8,2.5)]
        calls=[]
        class FakeModel:
            tokenizer=SimpleNamespace(detokenize=lambda ids,*args:official[ids[0]][0],
                                      merge_spm_timestamp=lambda stamps:stamps)
            @classmethod
            def from_pretrained(cls,*args): return cls()
            def _get_and_fix_timestamp(self,hyp,ids,dur):
                calls.append((hyp,ids,dur))
                return [(t,min(s,official[i-1][2]) if i else s,e)
                        for i,(t,s,e) in enumerate(official)]
            def transcribe(self,ids,waves):
                stamps=self._get_and_fix_timestamp({'timestamp':(
                    [s+.06 for _,s,_ in official],[e+.06 for _,_,e in official])},list(range(5)),3.)
                return [dict(text='台北 happy-ing',timestamp=stamps,confidence=.9)]
        fake=SimpleNamespace(FireRedAsr2=FakeModel,FireRedAsr2Config=lambda **kw:kw)
        torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None))
        with patch.dict('sys.modules',{'fireredasr2s.fireredasr2':fake,'torch':torch}), \
             patch('firered_lyrics.punctuation_boundaries',return_value=([4],[])):
            data=recognize_firered(dict(source='song.mkv',model_dir='unused',duration=3.,max_line_chars=1),
                                   np.zeros(48000,dtype=np.float32),16000,'cpu')
        self.assertEqual(len(calls),1)
        self.assertEqual(data['cues'][0]['text'],'台北 happy-ing')
        self.assertEqual([(w['start'],w['end']) for w in data['cues'][0]['words']],[(s,e) for _,s,e in official])
        recorded=data['lyric_verification']['recognized_audio_chunks'][0]
        self.assertEqual(recorded['result']['timestamp'][1][1],.8)
        self.assertEqual(recorded['independent_timestamp'][1][1],1.)
        project=LyricProject.from_dict(data)
        ass=build_ass(project,Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn(r'{\K70}台北{\k20}{\K50} happy{\K10}-{\K20}i{\K70}ng',ass)
        LyricsOptions(asr_model='firered',asr_language='auto',max_line_chars=1).validate()

    def test_punctuation_boundaries_cannot_rewrite_lyrics(self):
        from types import SimpleNamespace
        from firered_lyrics import punctuation_boundaries
        units=[dict(text=c,start=i,end=i+1,score=.9) for i,c in enumerate('台北的黄昏人海在浮沉')]
        fake=SimpleNamespace(process_with_timestamp=lambda rows:[dict(punc_sentences=[
            dict(punc_text='台北的黄昏，'),dict(punc_text='人海在浮沉。')])])
        configs=[]
        def config(**kwargs):
            configs.append(kwargs)
            return kwargs
        package=SimpleNamespace(FireRedPunc=SimpleNamespace(from_pretrained=lambda *a:fake),FireRedPuncConfig=config)
        with patch.dict('sys.modules',{'fireredasr2s.fireredpunc.punc':package}):
            boundaries,_=punctuation_boundaries(units,'unused','cpu')
            self.assertEqual(boundaries,[4,9])
            self.assertEqual(configs,[dict(use_gpu=False,sentence_max_length=18)])
            cues=group_native_units(units,sentence_after=boundaries)
            self.assertEqual([c['text'] for c in cues],['台北的黄昏','人海在浮沉'])
            fake.process_with_timestamp=lambda rows:[dict(punc_sentences=[dict(punc_text='台北的黎明')])]
            with self.assertRaisesRegex(ValueError,'拒绝改写'):punctuation_boundaries(units,'unused','cpu')
    def test_punctuation_input_contract_preserves_original_output(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from firered_lyrics import punctuation_boundaries
        texts=['整个',' orz',' Love',' Happy','-','i','ng',' 台北',' New York ']
        units=[dict(text=t,start=i,end=i+1,score=.9) for i,t in enumerate(texts)]
        original=deepcopy(units)
        def process(rows):
            self.assertEqual(rows,[[('整个',0,1),('orz',1,2),('love',2,3),
                ('happy',3,4),('-',4,5),('i',5,6),('ng',6,7),('台北',7,8),('newyork',8,9)]])
            return [dict(punc_sentences=[dict(punc_text='整个 orz love。'),
                dict(punc_text='Happy-ing 台北 newyork。')])]
        fake=SimpleNamespace(process_with_timestamp=process)
        package=SimpleNamespace(FireRedPunc=SimpleNamespace(from_pretrained=lambda *a:fake),FireRedPuncConfig=lambda **kw:kw)
        with patch.dict('sys.modules',{'fireredasr2s.fireredpunc.punc':package}):
            boundaries,_=punctuation_boundaries(units,'unused','cpu')
        self.assertEqual(boundaries,[2,8])
        self.assertEqual(units,original)
        cues=group_native_units(units,boundaries)
        self.assertEqual([w for c in cues for w in c['words']],original)
        project=LyricProject.from_dict(dict(schema=1,source='song.mkv',duration=10,
            engine='FireRedASR2-AED',timing='firered-native',language='Chinese',cues=cues))
        ass=build_ass(project,Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn(r'{\K100} orz{\K100} Love',ass)
        self.assertIn(r'{\K100}Happy{\K100}-{\K100}i{\K100}ng',ass)
        self.assertIn(r'{\K100} New York ',ass)

    def test_overlap_uses_matching_phrase_without_retiming(self):
        def unit(c,s,e):return dict(text=c,start=s,end=e,score=.9)
        old=[unit(c,i*.3,i*.3+.3) for i,c in enumerate('台北的黄昏人海')]
        new=[unit(c,.62+i*.3,.92+i*.3) for i,c in enumerate('的黄昏人海在浮沉')]
        result=merge_chunk_units(old,new)
        self.assertEqual(''.join(u['text'] for u in result),'台北的黄昏人海在浮沉')
        self.assertEqual(result[:2],old[:2]);self.assertEqual(result[2:],new)
        with self.assertRaises(ValueError):merge_chunk_units(old,[unit('错',.7,1)])

    def test_overlap_accepts_one_native_boundary_token_only_when_intervals_overlap(self):
        old=[dict(text=c,start=s,end=e,score=.9) for c,s,e in [('也',25.42,25.66),('是',25.66,25.98),('人',25.98,26.405)]]
        new=[dict(text=c,start=s,end=e,score=.9) for c,s,e in [('夜',25.43,25.71),('深',25.71,26.03),('人',26.03,26.55),('静',26.55,27.58)]]
        result=merge_chunk_units(old,new,boundary=24.45)
        self.assertEqual(''.join(u['text'] for u in result),'夜深人静')
        self.assertEqual(result,new)
        with self.assertRaises(ValueError):
            merge_chunk_units(old,[dict(text='错',start=26.03,end=26.55,score=.9)])
    def test_overlap_long_native_onset_matches_same_phrase_without_retiming(self):
        def unit(text,start,end):return dict(text=text,start=start,end=end,score=.9)
        old=[unit(' love',72.52,73.299),unit('恋',73.299,77.92),
             unit('爱',77.92,78.24),unit(' ing',78.24,79.425)]
        new=[unit('恋',77.63,77.91),unit('爱',77.91,78.87),
             unit(' ing',78.87,79.71),unit(' happy',79.71,80.99)]
        joins=[]
        result=merge_chunk_units(old,new,boundary=77.45,diagnostics=joins)
        self.assertEqual(result,old[:1]+new)
        self.assertEqual(''.join(u['text'] for u in result),' love恋爱 ing happy')
        self.assertEqual(joins[0]['matched_tokens'],3)
        self.assertEqual(joins[0]['discarded_context'],old[1:])
        self.assertTrue(all(a['end']<=b['start'] for a,b in zip(result,result[1:])))
        # The same chorus at another time is not duplicate context.
        later=[dict(u,start=u['start']+10,end=u['end']+10) for u in new]
        self.assertEqual(merge_chunk_units(old,later),old+later)
        # A similar ending without an intersecting interval is not an anchor.
        unrelated=[unit('恋',77.93,78.1),unit('爱',78.25,78.5),
                   unit(' ing',79.43,79.7)]
        with self.assertRaises(ValueError):merge_chunk_units(old,unrelated)

    def test_missing_opening_recovered_but_good_reference_homophone_retained(self):
        rows=['的黄昏人海在浮沉','我也在浮沉']
        fixed,edits=repair_reference_opening(rows,['台北的黄昏，人还在浮沉，我也在。'])
        self.assertEqual(fixed,['台北的黄昏人海在浮沉','我也在浮沉'])
        self.assertEqual(rows[0],'的黄昏人海在浮沉')
        self.assertEqual(edits[0]['inserted'],'台北')

    def test_no_blind_replacement_or_credit_prepend(self):
        rows=['的黄昏人海在浮沉']
        for asr in ['作词的黄昏人海在浮沉','感谢观看的黄昏人海在浮沉','毫无关系的歌词内容','台北的黎明街头独自沉默','王杰，的黄昏人海在浮沉']:
            self.assertEqual(repair_reference_opening(rows,[asr])[0],rows)
        self.assertEqual(repair_reference_opening(['台北的黄昏'],['台北的黄昏'])[0],['台北的黄昏'])
        self.assertEqual(repair_reference_opening(rows,['王杰的黄昏人海在浮沉'],artist='王杰')[0],rows)

    def test_english_words_and_chinese_chars_keep_native_times(self):
        row=dict(text='台北 Hello-world',confidence=.9,timestamp=[('台',.1,.4),('北',.4,.9),('Hello',.9,1.5),('-',1.5,1.6),('world',1.6,2)])
        units=native_units(row,20,3)
        self.assertEqual([u['text'] for u in units],['台','北',' Hello','-','world'])
        self.assertEqual(units[-1]['end'],22)
        cues=group_native_units(units)
        self.assertEqual([u for c in cues for u in c['words']],units)
        project=LyricProject.from_dict(dict(schema=1,source='song.mkv',duration=24,language='Chinese',timing='firered-native',engine='FireRedASR2-AED',cues=cues))
        project.validate(require_words=True)
        ass=build_ass(project,Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn(r'{\K60} Hello{\K10}-{\K40}world',ass)
        self.assertNotIn(r'{\K50}H{',ass)

    def test_ass_removes_leading_space_before_first_lyric_word(self):
        row=dict(text=' baby你就是我的唯一',confidence=.9,timestamp=[
            ('baby',.12,2.0),('你',2.0,2.44),('就',2.44,2.88),
            ('是',2.88,3.32),('我',3.32,3.80),('的',3.80,4.28),
            ('唯',4.28,4.64),('一',4.64,5.84)])
        units=native_units(row,78.19,8)
        cues=group_native_units(units)
        project=LyricProject.from_dict(dict(schema=1,source='song.mkv',duration=90,
            language='Chinese',timing='firered-native',engine='FireRedASR2-AED',cues=cues))
        ass=build_ass(project,Path(__file__).with_name('lyrics_template.ass'))
        self.assertIn(r'{\K188}baby{\K44}你',ass)
        self.assertNotIn(r'{\K188} baby',ass)

    def test_reject_missing_equal_allocation_overlap_and_text_mismatch(self):
        for row in [dict(text='台北'),dict(text='台北',timestamp=[('台',0,1),('北',.5,2)]),dict(text='台北',timestamp=[('台',0,1)])]:
            with self.assertRaises(ValueError): native_units(row,0,3)

    def test_configured_width_does_not_force_twelve_character_lines(self):
        units=[dict(text=c,start=i*.2,end=i*.2+.2,score=.9) for i,c in enumerate('一二三四五六七八九十甲乙丙')]
        groups=group_native_units(units)
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0]['words'],units)
        groups=group_native_units(units)
        self.assertEqual([len(c['words']) for c in groups],[13])
        self.assertEqual([u for c in groups for u in c['words']],units)

    def test_lyric_sentences_keep_relationship_and_air_words_intact(self):
        lines=['陪你熬夜聊天到爆肝也没关系','陪你逛街逛成扁平足也没关系',
               '你是空气但是好闻胜过了空气','你是阳光但是却能照进半夜里']
        units=[dict(text=c,start=i*.2,end=(i+1)*.2,score=.9) for i,c in enumerate(''.join(lines))]
        boundaries=[]; position=0
        for line in lines:
            position+=len(line);boundaries.append(position-1)
        cues=group_native_units(units,sentence_after=boundaries)
        self.assertEqual([c['text'] for c in cues],lines)
        self.assertEqual([u for c in cues for u in c['words']],units)

    def test_single_word_sentence_never_borrows_from_previous_sentence(self):
        units=[dict(text=c,start=i*.2,end=(i+1)*.2,score=.9) for i,c in enumerate('台北的黄昏啊人海在浮沉')]
        cues=group_native_units(units,sentence_after=[4,5])
        self.assertEqual([c['text'] for c in cues],['台北的黄昏','啊','人海在浮沉'])
        self.assertEqual([u for c in cues for u in c['words']],units)

    def test_long_sentence_is_not_split_or_limited(self):
        text='台北的黄昏人海在浮沉我也在浮沉'*12
        units=[dict(text=c,start=i*.2,end=(i+1)*.2,score=.9) for i,c in enumerate(text)]
        cues=group_native_units(units,sentence_after=[len(units)-1])
        self.assertEqual([c['text'] for c in cues],[text])
        project=LyricProject.from_dict(dict(schema=1,source='song.mkv',duration=50,language='Chinese',engine='FireRedASR2-AED',timing='firered-native',cues=cues))
        project.validate(require_words=True)
        build_ass(project,Path(__file__).with_name('lyrics_template.ass'))
        self.assertEqual([u for c in cues for u in c['words']],units)

    def test_only_selected_model_assets_required(self):
        with tempfile.TemporaryDirectory() as folder:
            from firered_lyrics import FIRERED_FILES, FIRERED_PUNC_FILES
            root=Path(folder);(root/'FireRedASR2-AED').mkdir()
            for f in FIRERED_FILES:(root/'FireRedASR2-AED'/f).write_bytes(b'x')
            for f in FIRERED_PUNC_FILES:
                path=root/'FireRedPunc'/f;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'x')
            options=LyricsOptions(asr_model='firered',asr_language='zh',model_dir=folder)
            options.validate()
            self.assertTrue(all(r[2] for r in lyrics_assets(options)[2]))
            with self.assertRaises(ValueError):replace(options,asr_language='id').validate()

    def test_pipeline_firered_skips_reference_search(self):
        from test_pipeline_outputs import PipelineOutputTests
        fixture=PipelineOutputTests('test_success_retains_only_numbered_mkv_ass_log_with_real_mux')
        fixture.setUp()
        try:
            import auto_pipeline as pipeline
            with patch.object(pipeline,'_find_reference_lines',side_effect=AssertionError('FireRed must not fetch LRC')):
                pipeline.run_pipeline(fixture.app,replace(fixture.options,asr_model='firered'))
            self.assertEqual(fixture.recognize.call_args.args[1].asr_model,'firered')
            self.assertIsNone(fixture.recognize.call_args.kwargs['reference_lines'])
        finally:fixture.doCleanups()

    def test_worker_corrects_reference_before_fresh_alignment(self):
        from unittest.mock import MagicMock
        import numpy as np
        import lyrics_worker as worker
        torch,sf,transformers,qwen=[MagicMock() for _ in range(4)]
        torch.get_num_threads.return_value=4
        sf.read.return_value=(np.zeros(16000),16000)
        cue=worker.Cue(.1,.8,'台北的黄昏人海在浮沉',[worker.Word('台北的黄昏人海在浮沉',.1,.8)])
        with tempfile.TemporaryDirectory() as folder:
            req=Path(folder)/'request.json';result=Path(folder)/'result.json'
            req.write_text(json.dumps(dict(schema=1,mode='align',source='song.mkv',audio='a.wav',duration=1,
                model_dir=folder,engine='cpu',asr_language='zh',reference_lines=['的黄昏人海在浮沉'],
                reference_timed_lines=[dict(text='的黄昏人海在浮沉',start=.5)])),encoding='utf-8')
            with patch.dict('sys.modules',dict(torch=torch,soundfile=sf,transformers=transformers,qwen_asr=qwen)), \
                 patch.object(worker,'_load_qwen',return_value=(object(),'Qwen3-ASR-1.7B')), \
                 patch.object(worker,'_recognize_chunks',return_value=(['台北的黄昏，人还在浮沉，我也在。'],'zh',[])), \
                 patch.object(worker,'_mms_ctc_align',return_value=([cue],'test','ctc-peaks','Chinese')) as align:
                worker.main(req,result)
            self.assertEqual(align.call_args.args[4],['台北的黄昏人海在浮沉'])
            self.assertIsNone(align.call_args.kwargs['timed_lines'])
            project=json.loads(result.read_text(encoding='utf-8'))
            self.assertEqual(project['lyric_verification']['reference_repairs'][0]['inserted'],'台北')

    def test_backend_rejects_upstream_uniform_fallback(self):
        import numpy as np
        from types import SimpleNamespace
        from firered_lyrics import recognize_firered
        class FakeModel:
            @classmethod
            def from_pretrained(cls,*args):return cls()
            tokenizer=SimpleNamespace(detokenize=lambda ids:'台北')
            def transcribe(self,ids,waves):
                # Missing native alignment must fail before upstream's equal
                # allocation method can manufacture apparently valid times.
                self._get_and_fix_timestamp({'timestamp':None},[1,2],1)
                raise AssertionError('should not reach fallback')
        fake=SimpleNamespace(FireRedAsr2=FakeModel,FireRedAsr2Config=lambda **kw:kw)
        with patch.dict('sys.modules',{'fireredasr2s.fireredasr2':fake}):
            with self.assertRaisesRegex(ValueError,'拒绝平均分配'):
                recognize_firered(dict(model_dir='unused'),np.zeros(16000,dtype=np.float32),16000,'cpu')

if __name__=='__main__':unittest.main()
