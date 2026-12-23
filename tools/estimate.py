"""Scenario arithmetic. Replace assumptions with measured aggregate throughput."""
import json,math,sys
def calculate(c):
    for k,v in c.items():
        if k=='scenario':continue
        if type(v) not in (int,float) or not math.isfinite(v) or v<=0:
            raise ValueError(f'expected a positive number for {k}')
    if max(c['usable_fraction'],c['real_fraction'])>1 or c['storage_multiplier']<1:
        raise ValueError('bad fraction or storage overhead')
    batch=c['data_replicas']*c['microbatch']*c['accumulation']
    draws=batch*c['updates']
    if c['gpus']<c['data_replicas']:raise ValueError("expected at least one GPU per replica")
    h=draws/c['aggregate_samples_s']/3600
    per_hour=3600*c['usable_fraction']/(c['episode_s']+c['reset_s'])
    gb=c['camera_count']*c['mbps_per_camera']*3600/8000
    return {'scenario':c['scenario'],'global_batch':batch,'total_draws':draws,
        'real_anchor_draws_per_available_anchor':draws*c['real_fraction']/c['eligible_real_anchors'],
        'training_hours_before_overhead':h,'reserved_gpu_hours_including_overhead':h*(1+c['overhead_fraction'])*c['gpus'],
        'usable_episodes_per_station_hour':per_hour,'staffed_station_hours':c['target_episodes']/per_hour,
        'wall_hours_with_parallel_stations':c['target_episodes']/per_hour/c['stations'],
        'video_GB_per_recorded_hour':gb,'stored_TB_with_multiplier':gb*c['recorded_hours']*c['storage_multiplier']/1000,
        'model_state_GB_before_sharding':c['params_billion']*c['state_bytes_per_param'],
        'separate_text_pretrain_hours':c['lm_tokens']/c['aggregate_lm_tokens_s']/3600}
if __name__=='__main__':
    if len(sys.argv)!=2:sys.exit('usage: estimate.py capacity.json')
    with open(sys.argv[1]) as f: print(json.dumps(calculate(json.load(f)),indent=2))
