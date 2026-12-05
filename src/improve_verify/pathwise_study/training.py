"""无tracker分支独立三遍训练；不续训其他验证方法的权重。"""
from dataclasses import asdict
import json
import signal
import time

from baseline.common.training_config import read_json, write_json
from baseline.common.training_helpers import (seed_everything, stream_indices, save_checkpoint,
    validate_checkpoint, load_training_state)
from baseline.common.data_schema import grid_from_record
from improve_verify.tracker_components.training import state_check
from improve_verify.pathwise_study import config
from improve_verify.pathwise_study.network import MultitaskVerifier, Verifier, feature, structured_update


def evaluate_pending(directory, network, tokenizer, dev, cfg, resource, state, binding, checkpoint):
    step = state['global_step']
    if step not in cfg['evaluate_steps']:
        return
    path = directory/f'evaluations/step_{step:04d}.json'
    if path.exists():
        report = read_json(path)
        if report['fingerprint'] != binding['fingerprint'] or report['step'] != step:
            raise ValueError('开发诊断来源不符')
    else:
        from baseline.planning.verification import metrics
        verifier = Verifier(network, tokenizer, cfg, resource)
        predictions = []
        for row in dev:
            prediction, detail = verifier(grid_from_record(row), row['candidate_plan'])
            predictions.append({'sample_id': row['sample_id'], 'prediction': asdict(prediction), 'detail': detail})
        write_json(path, {'fingerprint': binding['fingerprint'], 'step': step, 'count': len(dev),
            'panels': {'C140': metrics(dev[:140], predictions[:140]),
                       'G60': metrics(dev[140:], predictions[140:])},
            'predictions': predictions, 'selection': 'diagnostic_only_fixed_third_epoch'})
    if step not in state['evaluated_steps']:
        state['evaluated_steps'].append(step)
        checkpoint(['latest'])


def run(model, device='cuda:0', min_free_gib=4.):
    import torch
    from transformers import AutoTokenizer
    cfg, train, dev, binding = config.training_binding(model, verify_weights=True)
    directory = config.ROOT/cfg['run_directory']
    if (directory/'completed.json').exists():
        config.completed_no_tracker(model)
        return read_json(directory/'completed.json')
    if (directory/'run.json').exists() and read_json(directory/'run.json') != binding:
        raise ValueError('训练配置、源码或数据变更，拒绝覆盖/续用')
    target = config.require_device(device, min_free_gib)
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/'run.json', binding)
    with config.budget(model, 'no_tracker_train') as resource:
        seed_everything(42); torch.cuda.reset_peak_memory_stats(); began = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(config.ROOT/cfg['model_directory'], local_files_only=True)
        network = MultitaskVerifier.from_backbone(config.ROOT/cfg['model_directory']).to(target)
        features = [feature(tok, grid_from_record(r), r['candidate_plan'],
                            cfg['verify_source_tokens'], r['trace_labels']) for r in train]
        groups = {}
        for name, parameter in network.named_parameters():
            lr = cfg['head_learning_rate'] if name.startswith('classifier.') else cfg['learning_rate']
            decay = 0. if name.endswith('bias') or 'layer_norm' in name else cfg['weight_decay']
            groups.setdefault((lr, decay), []).append(parameter)
        opt = torch.optim.AdamW([{'params': parameters, 'lr': lr, 'weight_decay': wd}
                                for (lr, wd), parameters in groups.items()])
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(step/cfg['warmup_updates'], 1.))
        if (directory/'latest').exists():
            meta = validate_checkpoint(directory/'latest', binding['fingerprint']); state = meta['state']
            state_check(state, read_json(directory/'progress.json'), cfg, len(train))
            from safetensors.torch import load_model
            load_model(network, str(directory/'latest/model.safetensors'), strict=True, device=str(target))
            if load_training_state(directory/'latest', opt, scheduler, target) != state:
                raise ValueError('优化器/RNG状态不符')
        else:
            if (directory/'progress.json').exists():
                raise ValueError('存在未提交暴露而无快照，拒绝重放训练记录')
            state = {'global_step': 0, 'consumed_examples': 0, 'evaluated_steps': [], 'role': 'verify'}
            write_json(directory/'progress.json', {'reserved_examples': 0, 'completed_updates': 0})
            save_checkpoint(directory, ['latest'], network, tok, opt, scheduler, state, binding)
        checkpoint = lambda aliases: save_checkpoint(directory, aliases, network, tok, opt, scheduler, state, binding)
        stopped = {'value': False}
        def stop(*_):
            stopped['value'] = True
        handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            evaluate_pending(directory, network, tok, dev, cfg, resource, state, binding, checkpoint)
            while state['global_step'] < cfg['max_updates']:
                if stopped['value'] or resource.remaining_seconds < 90:
                    checkpoint(['latest'])
                    return {'status': 'stopped', 'state': state}
                indices = stream_indices(len(train), 42, state['consumed_examples'], 4)
                write_json(directory/'progress.json', {'reserved_examples': state['consumed_examples']+4,
                                                       'completed_updates': state['global_step']})
                update = structured_update(network, opt, scheduler, [features[i] for i in indices], tok, cfg)
                state['global_step'] += 1; state['consumed_examples'] += 4
                write_json(directory/'progress.json', {'reserved_examples': state['consumed_examples'],
                                                       'completed_updates': state['global_step']})
                with (directory/'training.jsonl').open('a') as stream:
                    stream.write(json.dumps({'step': state['global_step'], 'consumed': state['consumed_examples'],
                                             **update})+'\n')
                if state['global_step'] % cfg['checkpoint_every_updates'] == 0:
                    checkpoint(['latest'])
                evaluate_pending(directory, network, tok, dev, cfg, resource, state, binding, checkpoint)
                if state['global_step'] % 100 == 0:
                    print(f'{model}/pathwise/no_tracker: {state["global_step"]}/750', flush=True)
            state_check(state, read_json(directory/'progress.json'), cfg, len(train))
            checkpoint(['latest'])
            result = {'status': 'complete', 'fingerprint': binding['fingerprint'], 'state': state,
                'seconds': time.perf_counter()-began, 'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
            write_json(directory/'completed.json', result)
            return result
        except BaseException:
            if read_json(directory/'progress.json') == {'reserved_examples': state['consumed_examples'],
                                                        'completed_updates': state['global_step']}:
                checkpoint(['latest'])
            raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
