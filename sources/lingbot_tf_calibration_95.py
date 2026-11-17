"""Offline, disjoint-scene calibration of the published TF signals.

The 95% empirical precision operating rule is our reproduction choice, not an
author-released procedure, statistical guarantee, or human-quality label.
"""
import json
import numpy as np
import torch
from lingbot_speculative_forcing_95 import SpeculativeForcing, nearest_clean, smooth_scores
from lingbot_speculative_observer_01 import observe_sample


def select_prefix(scores, delta_count, delta_good, delta_saved, precision=.95):
    if len(scores) == 0:
        return dict(threshold=-1., accepted=0, good=0, saved=0, precision=None)
    order = np.argsort(scores, kind='stable')
    x = scores[order]
    n = np.cumsum(delta_count[order])
    good = np.cumsum(delta_good[order])
    saved = np.cumsum(delta_saved[order])
    ends = np.r_[x[:-1] != x[1:], True]
    valid = ends & (n > 0) & (good >= precision*n)
    choices = np.flatnonzero(valid)
    if not len(choices):
        return dict(threshold=-1., accepted=0, good=0, saved=0, precision=None)
    winner = choices[np.argmax(saved[choices])]
    return dict(threshold=float(x[winner]), accepted=int(n[winner]), good=int(good[winner]),
                saved=int(saved[winner]), precision=float(good[winner]/n[winner]))


def select_thresholds(score, label):
    assert score.shape == label.shape and score.ndim == 2 and score.shape[0] == 3
    assert np.isfinite(score).all()
    n = score.shape[1]
    red = select_prefix(score[0], np.ones(n,dtype=np.int64), label[0].astype(np.int64),
                        np.full(n,3,dtype=np.int64))
    remain = score[0] > red['threshold']
    a, b = score[1,remain], score[2,remain]
    ga, gb = label[1,remain].astype(np.int64), label[2,remain].astype(np.int64)
    second_earlier = b < a
    # Threshold sweep events: a token can first commit at step3, then switch
    # to the earlier step2 as the shared threshold grows. Update both label
    # and saved-work count on that switch, rather than double-counting it.
    event_score = np.r_[a, b[second_earlier]]
    event_n = np.r_[(~second_earlier).astype(np.int64), np.ones(second_earlier.sum(),dtype=np.int64)]
    event_good = np.r_[np.where(second_earlier,ga-gb,ga), gb[second_earlier]]
    event_saved = np.r_[np.where(second_earlier,1,2), np.ones(second_earlier.sum(),dtype=np.int64)]
    stab = select_prefix(event_score,event_n,event_good,event_saved)
    total_n = red['accepted'] + stab['accepted']
    return dict(red=red, stability=stab, calibration_tokens=n,
        oracle_teacher_predicted_mean_steps=4-(red['saved']+stab['saved'])/n,
        combined_empirical_precision=(red['good']+stab['good'])/total_n if total_n else None,
        runtime_quality_guarantee=False)


class Calibration(SpeculativeForcing):
    def __init__(self, *args, **kwargs):
        kwargs['mode'] = 'all_active'
        super().__init__(*args, **kwargs)
        self.observations = []

    def sample(self, initial_noise, predict_flow, rng=None):
        drafts = []
        result = observe_sample(self.scheduler, self.native_sample, initial_noise,
            predict_flow, rng, lambda step,clean,t,s: drafts.append(clean.detach().clone()))
        assert len(drafts) == 4
        patch = self.transformer.patchify_and_maybe_split_cp
        tokens = [patch(x).float() for x in drafts]
        final = tokens[-1]
        sigma = final.norm(dim=-1).median().clamp_min(1e-8)
        history = self.history if len(self.history) < 18 else self.history[:6]+self.history[-11:]
        bank = ([self.reference] if self.reference is not None else []) + history
        assert bank
        raw_scores = [nearest_clean(tokens[0],torch.cat(bank,dim=-2))] + [
            (tokens[k]-tokens[k-1]).norm(dim=-1).flatten() for k in [1,2]]
        scores = torch.stack([smooth_scores(x,1,self.height,self.width) for x in raw_scores])
        gaps = torch.stack([(x-final).norm(dim=-1).flatten()/sigma for x in tokens[:3]])
        index = self.last_cache.autoregressive_index
        if index >= 18:
            self.observations.append(dict(index=index,scores=scores.cpu(),gaps=gaps.cpu(),
                                          median_final_norm=float(sigma)))
        self.last_clean = result.detach()
        self.history.append(patch(result).detach())
        if len(self.history)>18:self.history=self.history[:6]+self.history[-12:]
        self.rows.append(dict(active_tokens=[1560]*4,mean_steps=4.,score_summary=[],
                              offline_oracle_calibration=True,used_for_fit=index>=18))
        return result

    def export(self, folder):
        assert self.observations
        raw = folder/'calibration_arrays.pt'
        torch.save(self.observations,raw)
        scores = torch.cat([x['scores'] for x in self.observations],dim=1).numpy()
        gaps = torch.cat([x['gaps'] for x in self.observations],dim=1).numpy()
        selection = select_thresholds(scores,gaps<=.24)
        selection.update(schema='specforcing_tf_local_calibration95/v1',oracle_epsilon=.24,
            required_empirical_precision=.95,scene='00',held_out_scene='01',
            excluded_startup_blocks=18,fit_blocks=[x['index'] for x in self.observations],
            raw_path=str(raw),score_representation='64channel DiTpatch latent tokens, rawL2 before Gaussian',
            median_final_norm_range=[min(x['median_final_norm'] for x in self.observations),
                                     max(x['median_final_norm'] for x in self.observations)],
            author_implementation=False,local_adaptation=True,human_quality_accepted=False)
        (folder/'calibration.json').write_text(json.dumps(selection,indent=2)+'\n')
        return selection


def cpu_check():
    rng = np.random.default_rng(95)
    for _ in range(20):
        scores = rng.integers(0,15,(3,80))/10
        label = rng.random((3,80)) < .98
        result = select_thresholds(scores,label)
        redmask = scores[0] <= result['red']['threshold']
        best = 0
        for threshold in np.r_[-1.,np.unique(scores[1:])]:
            a = (~redmask) & (scores[1]<=threshold)
            b = (~redmask) & (~a) & (scores[2]<=threshold)
            n = a.sum()+b.sum()
            good = label[1,a].sum()+label[2,b].sum()
            saved = 2*a.sum()+b.sum()
            if n and good>=.95*n:best=max(best,saved)
        assert result['stability']['saved'] == best
    assert not torch.cuda.is_initialized()
    print('Calibration threshold sweep matches independent brute-force decisions including ties')


if __name__ == '__main__':
    cpu_check()
