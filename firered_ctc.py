"""Torch-only standard CTC Viterbi path for runtimes without TorchAudio.

No free-background states, duration estimates, or alternate model are used.
The decoder path is passed to FireRed's original timestamp conversion.
"""
def forced_align(log_probs, targets, blank=0):
    import torch
    if log_probs.shape[0] != 1 or targets.shape[0] != 1:
        raise ValueError('CTC alignment requires a single utterance')
    probs = log_probs[0].detach().float().cpu()
    labels = targets[0].detach().long().cpu()
    frames = probs.shape[0]
    if not len(labels) or frames < len(labels) + int((labels[1:]==labels[:-1]).sum()):
        raise ValueError('CTC frames cannot cover transcript')
    if bool((labels==blank).any()):
        raise ValueError('CTC targets contain blank')
    states = 2*len(labels)+1
    extended = torch.full((states,),blank,dtype=torch.long)
    extended[1::2] = labels
    previous = torch.full((states,),float('-inf'))
    previous[:2] = probs[0,extended[:2]]
    trace = torch.zeros((frames,states),dtype=torch.uint8)
    skip = torch.zeros(states,dtype=torch.bool)
    skip[2:] = (extended[2:]!=blank)&(extended[2:]!=extended[:-2])
    for t in range(1,frames):
        one = torch.full_like(previous,float('-inf')); one[1:]=previous[:-1]
        two = torch.full_like(previous,float('-inf')); two[2:]=previous[:-2]; two[~skip]=float('-inf')
        best, move = torch.stack((previous,one,two)).max(0)
        previous = best+probs[t,extended]
        trace[t] = move
    state = states-2+int(previous[-1]>previous[-2])
    if not torch.isfinite(previous[state]): raise ValueError('No finite CTC path')
    path=torch.empty(frames,dtype=torch.long)
    for t in range(frames-1,-1,-1):
        path[t]=extended[state]
        state-=int(trace[t,state])
    scores=probs[torch.arange(frames),path]
    return path.unsqueeze(0),scores.unsqueeze(0)
