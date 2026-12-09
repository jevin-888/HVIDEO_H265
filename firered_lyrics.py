"""FireRed adapter: native token times, bounded chunks, no LRC or uniform timing."""
import math
import json
import re

ASR_MODELS = {'Qwen（参考歌词核对）': 'qwen', 'FireRedASR2-AED（直接识别，测试）': 'firered'}
FIRERED_FILES = ('model.pth.tar', 'dict.txt', 'cmvn.ark', 'train_bpe1000.model')
FIRERED_BEAM_SIZE = 3
FIRERED_SENTENCE_LENGTH = 18
FIRERED_PUNC_FILES = ('model.pth.tar', 'out_dict', 'chinese-bert-wwm-ext_vocab.txt',
    'chinese-lert-base/config.json', 'chinese-lert-base/pytorch_model.bin',
    'chinese-lert-base/tokenizer.json', 'chinese-lert-base/vocab.txt')


def model_log_view(result, chunk_index, chunk_start):
    """Rename fields only: timestamps are verbatim from transcribe(), in seconds."""
    stamps = result.get('timestamp') or []
    return dict(stage='model_return_before_processing', time_unit='seconds',
        time_origin='chunk_start', chunk_index=chunk_index, chunk_start_seconds=chunk_start,
        grouping='one_chunk_not_punctuation_sentences',
        sentences=[dict(begin_time=stamps[0][1] if stamps else None,
            end_time=stamps[-1][2] if stamps else None, text=result.get('text', ''),
            words=[dict(begin_time=start,end_time=end,text=text) for text,start,end in stamps])])


def project_log_view(cues):
    """Clearly separate selected, offset and grouped output from model returns."""
    return dict(stage='project_after_chunk_selection_and_grouping',time_unit='seconds',
        time_origin='video_start',sentences=[dict(begin_time=c['start'],end_time=c['end'],
            text=c['text'],words=[dict(begin_time=w['start'],end_time=w['end'],text=w['text'])
                for w in c['words']]) for c in cues])


def clean_token(text):
    return ''.join(c for c in str(text) if c.isalnum() or c in "'’").strip("'’")


def is_silence_token(text):
    """Identify FireRed's non-lyric timestamp markers."""
    return str(text or '').strip().casefold() in {
        '<sil>', '[sil]', '<silence>', '[silence]', 'sil', 'silence', '<blank>', '[blank]'
    }


def is_unknown_token(text):
    """FireRed unknown markers are decoder failures, never lyric text."""
    return str(text or '').strip().casefold() in {
        '<unk>', '[unk]', '<unknown>', '[unknown]', 'unk', 'unknown'
    }


def is_alignment_error(error):
    message = str(error)
    return ('CTC frames cannot cover transcript' in message or
            '未产生原生对齐时间' in message or
            '未提供独立 CTC 起点' in message)


def discard_unknown_noise(stamps):
    """Remove unknown markers and their adjacent one-letter noise runs.

    A normal English word is kept intact.  Only a run made solely from
    single-letter tokens, with an unknown marker immediately before or after
    it, is treated as decoder noise.  Native timestamps are never changed.
    """
    rows = list(stamps or [])
    remove = set(i for i, row in enumerate(rows) if is_unknown_token(row[0]))
    for index, row in enumerate(rows):
        if index in remove or not str(row[0]).strip() or len(str(row[0]).strip()) != 1:
            continue
        left = index
        while left - 1 >= 0 and left - 1 not in remove and len(str(rows[left - 1][0]).strip()) == 1:
            left -= 1
        right = index
        while right + 1 < len(rows) and right + 1 not in remove and len(str(rows[right + 1][0]).strip()) == 1:
            right += 1
        adjacent_unknown = (left - 1 in remove) or (right + 1 in remove)
        if adjacent_unknown and right - left + 1 >= 2:
            remove.update(range(left, right + 1))
    return [row for index, row in enumerate(rows) if index not in remove], {
        'removed_indices': sorted(remove),
        'removed_tokens': [rows[i][0] for i in sorted(remove)],
    }


def _filtered_transcript(transcript, rows, removed_indices):
    """Rebuild the transcript after removing decoder-only timestamp rows."""
    text = str(transcript or '')
    position = 0
    output = []
    for index, row in enumerate(rows):
        token = str(row[0])
        whitespace_start = position
        while position < len(text) and text[position].isspace():
            position += 1
        if not text.startswith(token, position):
            return text
        if index not in removed_indices:
            output.append(text[whitespace_start:position] + token)
        position += len(token)
    output.append(text[position:])
    return ''.join(output)


def independent_timestamps(hyp, ids, duration, tokenizer):
    """Keep CTC onsets independent of the preceding estimated token end.

    Retain upstream's 60 ms feature-clock shift and subword merge. Upstream
    min(start, last_end) backfills gaps into the NEXT lyric; do not apply it.
    These are adapter times, not the unmodified public model response.
    """
    starts, ends = hyp['timestamp']
    if len(ids) != len(starts) or len(ids) != len(ends):
        raise ValueError('FireRed 原生对齐时间与 token 数量不一致')
    stamps = []
    for token_id, start, end in zip(ids, starts, ends):
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError('FireRed 原生对齐时间无效')
        token = tokenizer.detokenize([token_id], '', False).lower()
        stamps.append([token, round(max(0., start-.06), 3),
                       round(min(duration, max(0., end-.06)), 3)])
    return tokenizer.merge_spm_timestamp(stamps)


def refine_vocal_ends(units, audio, rate):
    """Shorten an estimated end only at a stable, sustained vocal pause.

    Never move onsets, cap a genuine long note, or extend into another token.
    Use separated vocals only (caller checks); disagreements stay unmodified.
    """
    import numpy as np
    result = [dict(unit) for unit in units]
    audit = []
    step = max(1, round(rate*.01))
    for index, unit in enumerate(result):
        start, end = unit['start'], unit['end']
        if end-start < .6:
            continue
        samples = np.asarray(audio[round(start*rate):round(end*rate)], dtype=np.float32)
        frames = len(samples)//step
        if frames < 60:
            continue
        rms = np.sqrt(np.mean(samples[:frames*step].reshape(-1, step)**2, axis=1))
        level = float(np.percentile(rms[:min(60,frames)], 90))
        record = dict(index=index, text=unit['text'], start=start,
                      original_end=end, end=end, method='unresolved')
        if level < .0001:
            record['reason'] = 'no_clear_vocal_at_onset'
            audit.append(record)
            continue
        candidates = []
        for ratio in (.03, .06):
            quiet = rms < level*ratio
            candidate = None
            for frame in range(10, frames-30+1):
                # At least 80 ms of actual sound before a 300 ms quiet run.
                if quiet[frame:frame+30].all() and np.count_nonzero(~quiet[:frame]) >= 8:
                    candidate = start + frame*step/rate + .04
                    break
            candidates.append(candidate)
        record['candidates'] = candidates
        # Permit a release envelope within one quiet-run duration, selecting
        # the LATER candidate so a slow decay is not cut at the louder gate.
        if all(value is not None for value in candidates) and abs(candidates[0]-candidates[1]) <= .30:
            proposed = max(candidates)
            if end-proposed >= .2:
                unit['end'] = round(proposed, 4)
                record.update(end=unit['end'], method='vocal_pause_estimate')
        audit.append(record)
    return result, audit


def native_units(result, offset, duration):
    """Retain FireRed token text exactly; reject absent/invalid native times."""
    raw_stamps = result.get('timestamp')
    if not raw_stamps and clean_token(result.get('text', '')):
        raise ValueError('FireRed 未返回逐字时间，不能生成滚动字幕')
    raw_stamps = list(raw_stamps or [])
    stamps, noise_audit = discard_unknown_noise(raw_stamps)
    filtered_indices = set(noise_audit['removed_indices'])
    filtered_indices.update(i for i, row in enumerate(raw_stamps)
                            if is_silence_token(row[0]))
    transcript = _filtered_transcript(result.get('text', ''), raw_stamps,
                                      filtered_indices)
    units = []
    last = 0.0
    for text, start, end in stamps or []:
        text = str(text).strip()
        if not text or is_silence_token(text) or is_unknown_token(text):
            continue
        start, end = float(start), float(end)
        if not all(math.isfinite(v) for v in (start, end)) or start < last - .005 or end <= start or start < 0 or end > duration + .01:
            raise ValueError(f'FireRed 原生时间无效：{text} {start}–{end}')
        units.append(dict(text=text, start=round(offset+start, 4), end=round(offset+end, 4), score=float(result.get('confidence', 0))))
        last = end
    result['_unknown_noise_audit'] = noise_audit
    expected_text = ''.join(transcript.split())
    observed_text = ''.join(''.join(u['text'].split()) for u in units)
    expected_text = expected_text.replace('<unk>', '').replace('[unk]', '').replace('<unknown>', '').replace('[unknown]', '')
    if observed_text != expected_text:
        raise ValueError('FireRed 文字与时间戳数量不对应')
    # Recover exactly the spaces in the model transcript, never infer word breaks.
    position=0
    for unit in units:
        begin=position
        while position<len(transcript) and transcript[position].isspace(): position+=1
        if not transcript.startswith(unit['text'],position):
            raise ValueError('FireRed 原始文本与时间单元不一致')
        position+=len(unit['text'])
        unit['text']=transcript[begin:position]
    if transcript[position:].strip(): raise ValueError('FireRed 时间单元未覆盖完整文本')
    if units: units[-1]['text']+=transcript[position:]
    return units


def group_native_units(units, sentence_after=()):
    """Group original model tokens at sentence boundaries without width edits."""
    sentence_after = set(sentence_after)
    groups, current = [], []
    for position, unit in enumerate(units):
        if current and position-1 in sentence_after:
            groups.append(current); current=[]
        current.append(unit)
    if current: groups.append(current)
    cues=[]
    for group in groups:
        text=''.join(u['text'] for u in group).strip()
        cues.append(dict(start=group[0]['start'],end=group[-1]['end'],text=text,words=group,characters=[]))
    return cues


def mixed_phrase_boundaries(units, boundaries):
    """Separate substantial Chinese/English phrases, never split model tokens.

    An isolated English word inside Chinese stays in its original sentence.
    These are layout decisions only; words and acoustic times stay untouched.
    """
    result=set(boundaries)
    start=0
    for stop in sorted(set(boundaries) | {len(units)-1}):
        runs=[]
        for i in range(start,stop+1):
            text=units[i]['text'].strip()
            kind='latin' if re.fullmatch(r"[a-zA-Z'’ ]+",text) else 'other'
            if runs and runs[-1][0]==kind: runs[-1][2]=i
            else: runs.append([kind,i,i])
        for kind,lo,hi in runs:
            if kind!='latin' or hi-lo+1<3: continue
            if lo>start and lo-start>=3: result.add(lo-1)
            if hi<stop and stop-hi>=3: result.add(hi)
        start=stop+1
    return sorted(result)


def punctuation_boundaries(units, model_dir, device):
    """Use punctuation only as boundaries; never accept rewritten lyric text."""
    from pathlib import Path
    from fireredasr2s.fireredpunc.punc import FireRedPunc, FireRedPuncConfig
    model=FireRedPunc.from_pretrained(str(Path(model_dir)/'FireRedPunc'),
        FireRedPuncConfig(use_gpu=device=='cuda', sentence_max_length=FIRERED_SENTENCE_LENGTH))
    # FireRedPunc reconstructs tokens with its uncased BERT tokenizer, then
    # asserts equality with its timestamp input. Feed a separate normalized
    # view; original ASR text, spaces, case and times remain in units for ASS.
    punc_input=[(''.join(u['text'].split()).lower(),u['start'],u['end']) for u in units]
    result=model.process_with_timestamp([punc_input])
    sentences=result[0]['punc_sentences']
    boundaries=[];position=0
    for sentence in sentences:
        text=clean_token(sentence['punc_text']).casefold()
        actual=''
        while position<len(units) and len(actual)<len(text):
            actual+=clean_token(units[position]['text']).casefold();position+=1
        if actual!=text:
            raise ValueError('FireRed 标点分句与原始唱词不一致，拒绝改写歌词')
        boundaries.append(position-1)
    if position!=len(units):raise ValueError('FireRed 标点分句没有覆盖完整歌词')
    return boundaries,sentences


def chunk_bounds(audio, rate):
    """Choose quiet cuts at 8–12 s; caller adds two seconds of context.

    Singing with long intros and mixed English was lost or glued together in
    25–30 second decodes. Short windows keep the same native time contract.
    """
    import numpy as np
    length=len(audio)
    bounds=[0]
    while length-bounds[-1]>14*rate:
        lo=bounds[-1]+8*rate
        hi=min(length,bounds[-1]+12*rate)
        step=max(1,rate//10)
        powers=[float(np.mean(audio[p:p+step]**2)) for p in range(lo,hi,step)]
        bounds.append(lo+int(np.argmin(powers))*step+step//2)
    bounds.append(length)
    return [(a/rate,b/rate) for a,b in zip(bounds,bounds[1:])]


def merge_chunk_units(previous, current, *, boundary=None, diagnostics=None):
    """Join overlapping decodes at agreeing words, keeping one native clock.

    A midpoint cut can combine one chunk's long ending with the next chunk's
    earlier onset. Select an exact, time-local anchor and keep the new suffix
    together; never shorten a word or move its onset to hide an overlap.
    """
    if not previous: return list(current)
    if not current: return list(previous)
    if current[0]['start'] >= previous[-1]['end']-.005:
        return previous+current
    def same_native_interval(a,b):
        # Official timestamps can attach a preceding pause to the first token.
        # Matching ends plus intersecting intervals still identify that token;
        # disjoint repetitions must never be matched by their text alone.
        return (abs(a['start']-b['start'])<=.75 or (
            abs(a['end']-b['end'])<=.75 and
            min(a['end'],b['end'])>max(a['start'],b['start'])))
    candidates=[]
    for i,left in enumerate(previous):
        if left['end'] < current[0]['start']-1: continue
        for j,right in enumerate(current):
            if not same_native_interval(left,right): continue
            n=0
            while i+n<len(previous) and j+n<len(current):
                a,b=previous[i+n],current[j+n]
                if a['text'].strip()!=b['text'].strip() or not same_native_interval(a,b):break
                n+=1
            # Three matching tokens are the normal guard.  At a quiet cut the
            # recognizer can emit only the boundary token in both contexts,
            # though.  Accept that single token only when its native time
            # intervals really overlap; this removes duplicated context while
            # preserving every timestamp and still rejects unrelated text.
            boundary_match = (n >= 3 or (
                n == 1 and i == len(previous) - 1 and j == 0 and
                abs(left['start'] - right['start']) <= .15 and
                min(left['end'],right['end']) > max(left['start'],right['start'])))
            if boundary_match and (i==0 or previous[i-1]['end']<=right['start']+.005):
                candidates.append((n,-abs(left['start']-right['start']),i,j))
    if not candidates:
        # A recognizer can lose the shared word at a cut (especially in the
        # final quiet tail).  The overlap is context, not a second authoritative
        # timeline.  Keep the previous core prefix and only accept the new
        # decode from the next core boundary; trim any remaining overlap by
        # native end time.  This never shifts a timestamp and prevents a bad
        # context hallucination from aborting the whole ASS export.
        if boundary is not None:
            prefix = [u for u in previous if u['start'] < boundary]
            suffix = [u for u in current if u['start'] >= boundary]
            if suffix:
                cut = len(prefix)
                if prefix and prefix[-1]['end'] > suffix[0]['start'] + .005:
                    cut = next((i for i, u in enumerate(prefix)
                                if u['end'] > suffix[0]['start'] + .005), len(prefix))
                    prefix = prefix[:cut]
                if not prefix or prefix[-1]['end'] <= suffix[0]['start'] + .005:
                    if diagnostics is not None:
                        diagnostics.append(dict(method='boundary-fallback', boundary=boundary,
                            discarded_previous=previous[len(prefix):],
                            discarded_current=[u for u in current if u['start'] < boundary],
                            selected_context=suffix))
                    return prefix + suffix
            elif prefix:
                if diagnostics is not None:
                    diagnostics.append(dict(method='boundary-fallback-discard-context',
                        boundary=boundary, discarded_previous=previous[len(prefix):],
                        discarded_current=current, selected_context=[]))
                return prefix
        raise ValueError('FireRed 分段交界无法找到一致文字与时间，且没有可安全保留的核心片段')
    matched,_,i,j=max(candidates)
    suffix=list(current[j:])
    # A new chunk's FIRST token has no leading space. Restore the separator
    # observed for the SAME matched token in the previous model response.
    # Never guess how to split a glued token such as "downanyone".
    if i and j==0 and previous[i]['text'][:1].isspace() and not suffix[0]['text'][:1].isspace():
        separator=previous[i]['text'][:len(previous[i]['text'])-len(previous[i]['text'].lstrip())]
        suffix[0]=dict(suffix[0],text=separator+suffix[0]['text'])
    if diagnostics is not None:
        diagnostics.append(dict(method='native-phrase',boundary=boundary,
            matched_tokens=matched,discarded_context=previous[i:],
            selected_context=suffix))
    return list(previous[:i])+suffix


def join_with_context_retry(previous, current, *, boundary, lo, hi, decode, diagnostics):
    """Retry an ambiguous seam as ONE decode, retaining native token clocks.

    Replace the disputed tail only after joining the new decode to an earlier
    trustworthy anchor. Never accept an empty bridge as a successful repair.
    """
    try:
        return merge_chunk_units(previous,current,boundary=boundary,diagnostics=diagnostics)
    except ValueError as original:
        attempts=[]
        for context in (12.,20.,28.):
            start=max(0.,lo-context)
            if hi-start>40: continue
            if attempts and start==attempts[-1]['start']: continue
            print(f'FireRed 交界复查：{start:.3f}–{hi:.3f} 秒，合并上下文重新识别',flush=True)
            bridge,record=decode(start,hi,f'join-retry-{len(attempts)+1}')
            attempts.append(record)
            if not bridge:
                record['join_error']='empty_bridge'
                continue
            try:
                # An earlier match must lie before the original conflict.
                prefix=[u for u in previous if u['start']<lo]
                joined=merge_chunk_units(prefix,bridge,boundary=start,diagnostics=None)
            except ValueError as exc:
                record['join_error']=str(exc)
                continue
            diagnostics.append(dict(method='context-redecode',boundary=boundary,
                previous=previous,current=current,attempts=attempts,selected=joined))
            print('FireRed 交界复查成功：采用完整重识别片段，原始回包及被替换结果保留',flush=True)
            return joined
        diagnostics.append(dict(method='context-redecode-failed',boundary=boundary,
            previous=previous,current=current,attempts=attempts))
        raise ValueError('FireRed 交界扩大上下文重识别仍不一致，不能保证歌词完整：'
                         f'{lo:.3f}–{hi:.3f} 秒') from original


def recognize_firered(request, audio, rate, device):
    import numpy as np
    from pathlib import Path
    from fireredasr2s.fireredasr2 import FireRedAsr2, FireRedAsr2Config
    # Upstream supplies uniform timestamps when attention alignment is absent.
    # This fallback is not valid for karaoke; require native alignment instead.
    class TimedFireRed(FireRedAsr2):
        def _get_and_fix_timestamp(self, hyp, hyp_ids, dur):
            if hyp.get('timestamp') is None:
                raise ValueError('FireRed 未产生原生对齐时间，拒绝平均分配字时长')
            official = super()._get_and_fix_timestamp(hyp,hyp_ids,dur)
            self.karaoke_timestamp = independent_timestamps(hyp,hyp_ids,dur,self.tokenizer)
            self.ctc_timestamp = dict(starts=list(hyp['timestamp'][0]), ends=list(hyp['timestamp'][1]))
            return official
    print('加载 FireRedASR2-AED；原生逐字时间；不使用参考 LRC…',flush=True)
    print('FireRed 时间说明：保留 CTC 起点，不向上一字终点提前；分离人声的明确停顿辅助收尾。原始回包与适配时间分别记录，尾音仍需试听。',flush=True)
    config=FireRedAsr2Config(use_gpu=device=='cuda',use_half=False,
        beam_size=FIRERED_BEAM_SIZE,return_timestamp=True)
    print('FireRed 质量配置：'+json.dumps(dict(beam_size=FIRERED_BEAM_SIZE,
        use_half=False, core_seconds=[8,12], final_core_max_seconds=14,
        context_seconds=2, empty_retry_windows=2, empty_retry_min_rms=.002,
        sentence_max_length=FIRERED_SENTENCE_LENGTH),ensure_ascii=False),flush=True)
    model=TimedFireRed.from_pretrained('aed',str(Path(request['model_dir'])/'FireRedASR2-AED'),config)
    duration=len(audio)/rate
    windows=chunk_bounds(audio,rate)
    all_units, chunks, joins=[],[],[]
    alignment_failures=[]
    def decode_segment(lo,hi,index,attempt):
        # Official ndarray API expects PCM amplitude (not normalized float).
        wave=np.round(np.clip(audio[round(lo*rate):round(hi*rate)],-1,1)*32767).astype(np.int16)
        model.karaoke_timestamp = None
        model.ctc_timestamp = None
        result=model.transcribe([f'chunk-{index}-{attempt}'],[(rate,wave)])
        if len(result)!=1:
            raise ValueError('FireRed 推理失败或未返回结果，详见识别日志')
        row=result[0]
        # Log immediately, before native_units(), offsets, deduplication or punctuation.
        print('FireRed 模型原始 JSON（秒；片段内时间；仅字段展开，未校正/偏移/舍入；sentences 每项是识别片段）\n'
            +json.dumps(model_log_view(row,index+1,lo),ensure_ascii=False,indent=2),flush=True)
        print('FireRed 识别：'+str(row.get('text','')),flush=True)
        print('FireRed 原始逐字结果：'+json.dumps(dict(start=lo,end=hi,attempt=attempt,result=row),ensure_ascii=False),flush=True)
        if model.karaoke_timestamp is None:
            raise ValueError('FireRed 未提供独立 CTC 起点，无法执行歌词时间适配')
        adapted = dict(row, timestamp=model.karaoke_timestamp)
        print('FireRed 起点适配 JSON（秒；片段内时间；保留官方 60ms 特征偏移；取消上一字终点回填）\n'
            +json.dumps(dict(stage='adapter_independent_onsets', raw_ctc=model.ctc_timestamp,
                timestamp=adapted['timestamp']),ensure_ascii=False,indent=2),flush=True)
        units=native_units(adapted,lo,len(wave)/rate)
        return units,dict(start=lo,end=hi,attempt=attempt,result=row,
            raw_ctc=model.ctc_timestamp,independent_timestamp=adapted['timestamp'])

    def decode_optional(lo, hi, index, attempt):
        """Keep a bad short alignment from aborting an otherwise valid song."""
        try:
            return decode_segment(lo, hi, index, attempt)
        except ValueError as error:
            if not is_alignment_error(error):
                raise
            print(f'FireRed 片段对齐失败，跳过该次短窗口：{lo:.2f}–{hi:.2f} 秒；{error}', flush=True)
            return [], dict(start=lo, end=hi, attempt=attempt,
                            status='alignment_failed', error=str(error), result=None)

    def decode_with_alignment_retry(core_start, core_end, lo, hi, index):
        """Retry a CTC-frame mismatch with a wider native-time context."""
        try:
            return decode_segment(lo, hi, index, 'primary')
        except ValueError as error:
            if not is_alignment_error(error):
                raise
            failures = [dict(start=lo, end=hi, attempt='primary',
                             status='alignment_failed', error=str(error))]
            for attempt, context in enumerate((8., 16.), 1):
                retry_lo = max(0., core_start - context)
                if retry_lo >= lo - .001:
                    continue
                print(f'FireRed CTC 对齐复查：{retry_lo:.2f}–{hi:.2f} 秒，扩大上下文重试', flush=True)
                try:
                    units, retry = decode_segment(retry_lo, hi, index,
                                                   f'alignment-retry-{attempt}')
                except ValueError as retry_error:
                    if not is_alignment_error(retry_error):
                        raise
                    failures.append(dict(start=retry_lo, end=hi,
                                         attempt=f'alignment-retry-{attempt}',
                                         status='alignment_failed', error=str(retry_error)))
                    continue
                retry['status'] = 'alignment_recovered'
                return units, dict(retry, start=retry_lo, end=hi,
                    attempt='primary', original_error=str(error), retries=failures)
            print(f'FireRed CTC 对齐复查仍失败，保留已完成片段并跳过：{lo:.2f}–{hi:.2f} 秒', flush=True)
            return [], dict(start=lo, end=hi, attempt='primary',
                status='alignment_failed', error=str(error), retries=failures)

    for index,(core_start,core_end) in enumerate(windows):
        lo=max(0,core_start-2); hi=min(duration,core_end+2)
        print(f'FireRed 片段 {index+1}/{len(windows)}：{lo:.2f}–{hi:.2f} 秒',flush=True)
        units,record=decode_with_alignment_retry(core_start,core_end,lo,hi,index)
        record.update(core_start=core_start,core_end=core_end)
        record.setdefault('retries', [])
        # Energy is only a retry trigger, never evidence that lyrics exist.
        # Retry once with shifted short context; no recursion or fabricated text.
        segment=audio[round(lo*rate):round(hi*rate)]
        if not units and hi-lo>=8 and float(np.sqrt(np.mean(segment**2)))>=.002:
            mid=(lo+hi)/2
            print('FireRed 空结果复查：存在音频能量，改用两个重叠短窗口；不据能量推断歌词',flush=True)
            retry_units=[]
            for n,(a,b) in enumerate(((lo,min(hi,mid+2)),(max(lo,mid-2),hi))):
                recovered,retry=decode_optional(a,b,index,f'empty-retry-{n+1}')
                record['retries'].append(retry)
                retry_units=join_with_context_retry(retry_units,recovered,boundary=mid,
                    lo=a,hi=b,decode=lambda s,e,tag:decode_optional(s,e,index,tag),diagnostics=joins)
            units=retry_units
        record['selected_units']=units
        if not units and record.get('status') == 'alignment_failed':
            alignment_failures.append(record)
        all_units=join_with_context_retry(all_units,units,boundary=core_start,
            lo=lo,hi=hi,decode=lambda s,e,tag:decode_optional(s,e,index,tag),diagnostics=joins)
        chunks.append(record)
    if not all_units:
        if alignment_failures:
            raise ValueError(alignment_failures[-1].get('error',
                'FireRed 未产生原生对齐时间，拒绝平均分配字时长'))
        raise ValueError('FireRed 未识别出带时间的唱词')
    end_audit = []
    if request.get('audio_preprocess') == 'MDX vocal residual':
        all_units, end_audit = refine_vocal_ends(all_units,audio,rate)
    print('FireRed 收尾适配 JSON（分离人声停顿估计；不是原始模型时间）\n'
        +json.dumps(dict(stage='adapter_vocal_ends', enabled=request.get('audio_preprocess') == 'MDX vocal residual',
                        units=end_audit),ensure_ascii=False,indent=2),flush=True)
    del model
    import gc,torch
    gc.collect()
    if device=='cuda':torch.cuda.empty_cache()
    print('FireRed 标点模型辅助分行：长度预算 18（英文半权重），按模型分句概率选句界；中英文完整短语辅助换行，不修改字词时间',flush=True)
    boundaries,sentences=punctuation_boundaries(all_units,request['model_dir'],device)
    model_boundaries=list(boundaries)
    boundaries=mixed_phrase_boundaries(all_units,boundaries)
    cues=group_native_units(all_units,sentence_after=boundaries)
    print('FireRed 最终工程 JSON（秒；视频时间；已选段去重、加片段偏移及分行，不是原始返回）\n'
        +json.dumps(project_log_view(cues),ensure_ascii=False,indent=2),flush=True)
    language=request.get('asr_language','auto')
    language='Cantonese' if language=='yue' else ('Chinese' if any(re.search(r'[\u3400-\u9fff]',u['text']) for u in all_units) else 'English')
    warnings=[dict(text=u['text'],start=u['start'],end=u['end']) for u in all_units if u['end']-u['start']>3 or u['end']-u['start']<.04]
    return dict(source=request['source'],duration=float(request['duration']),schema=1,
        language=language,engine='FireRedASR2-AED',timing='firered-independent-vocal',cues=cues,
        lyric_verification=dict(available=False,needs_review=True,recognizer='FireRedASR2-AED',
            reference_name='',reference_lines=0,recognized_text=[c['text'] for c in cues],
            recognized_audio_chunks=chunks,native_timing_warnings=warnings,pause_boundaries=[],
            chunk_join_diagnostics=joins,
            vocal_end_adjustments=end_audit,
            punctuation_sentences=sentences,
            layout_boundaries=dict(model=model_boundaries, final=boundaries),
            recognition_config=dict(beam_size=FIRERED_BEAM_SIZE, core_seconds=[8,12],
                context_seconds=2, empty_retry_windows=2, empty_retry_min_rms=.002,
                sentence_max_length=FIRERED_SENTENCE_LENGTH),
            audio_preprocess=request.get('audio_preprocess','original mix'),
            note='使用 FireRed 原文字及独立 CTC 起点；分离人声停顿辅助收尾（估计，需试听）；原始回包单独保留。未使用参考 LRC，重叠片段去重，句界仅用于排版'))
