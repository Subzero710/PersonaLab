"""Continue the verified nine-view ocular SQP without rerunning the legacy probe.

Each accepted state has an immutable FP64 optimizer checkpoint, independent
native geometry verification, and the QP multipliers at the step origin.
Resumption requires an explicitly authenticated checkpoint and the original fit.
"""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import math
from time import perf_counter

import numpy as np
import torch

from ..benchmark.dataset import camera_to_record
from ..benchmark.storage import write_json
from ..facepoints_inference import digest
from .monitoring import optimization_record
from .sqp import fit_sqp_stage
from .sqp_checkpoint import file_digest, load_checkpoint, save_checkpoint
from .sqp_replay import check_periocular_options, periocular_options, prepare_replay


def _context(args, report, saved, config, layout):
    # Iteration budget and starting damping are the only mutable run controls.
    settings = config.to_dict()
    del settings['lm']['initial_damping']
    for stage in settings['stages']:
        del stage['iterations']
    root = Path(__file__).resolve().parents[1]
    return {'saved_fit_sha256': report['saved_fit_sha256'],
            'saved_parameters_sha256': report['saved_parameters_sha256'],
            'model': saved.model, 'observation_ids': list(saved.observation_ids),
            'input_hashes': report['input_hashes'], 'selection': asdict(saved.selection),
            'config': settings, 'layout': asdict(layout),
            'implementation_sha256': {str(p.relative_to(root)): file_digest(p)
                                      for p in sorted(root.rglob('*.py'))}}


@torch.no_grad()
def _verify(parameters, *, require_periocular=True, exhaustive=False):
    dental = parameters.dental.report(parameters, parameters.values())
    ocular = parameters.ocular.report(parameters, parameters.values(), full=True)
    if not (dental['all']['feasible'] and dental['compact']['feasible'] and ocular['feasible']):
        raise ValueError('Continuation state fails independent native geometry verification')
    peri = getattr(parameters, 'periocular', None)
    if peri is not None:
        snapshot = peri.snapshot(parameters, parameters.values(), exhaustive=exhaustive)
        if require_periocular and not snapshot.feasible:
            raise ValueError('Continuation state violates the nonlinear periocular domain')
        ocular['periocular'] = peri.report(snapshot, parameters.observation_ids)
    return dental, ocular


@torch.no_grad()
def _export_native(output, model, parameters):
    state = parameters.state(0, len(parameters.observation_ids))
    arrays = {name: getattr(state,name).detach().cpu().numpy() for name in
              ('identity','expression','rotations','translation')}
    np.savez_compressed(output/'final-native.npz', **arrays)
    write_json(output/'final-cameras.json', [{'id': identifier, 'camera': camera_to_record(camera)}
               for identifier,camera in zip(parameters.observation_ids,state.cameras,strict=True)])
    mesh = model.neutral(arrays['identity'])
    with (output/'neutral.obj').open('x') as stream:
        stream.write('# GNM native neutral, metres\n')
        np.savetxt(stream, mesh, fmt='v %.17g %.17g %.17g')
        np.savetxt(stream, model.triangles + 1, fmt='f %d %d %d')
    if parameters.config.periocular_reference is not None:
        written = []
        for obs in range(len(parameters.observation_ids)):
            vertices = model.head(state.identity, state.expression[obs], state.rotations[obs],
                                  state.translation[obs]).cpu().numpy()
            name = f'posed-{obs + 1:02d}.obj'
            with (output/name).open('x') as stream:
                stream.write('# GNM native articulated, metres\n')
                np.savetxt(stream, vertices, fmt='v %.17g %.17g %.17g')
                np.savetxt(stream, model.triangles + 1, fmt='f %d %d %d')
            written.append({'observation': parameters.observation_ids[obs], 'file': name})
        write_json(output/'posed-meshes.json', written)


@torch.no_grad()
def continuation(args, report):
    model, saved, config, data, parameters, layout, run, values, stats = prepare_replay(
        args, report, iterations=args.iterations)
    context = _context(args, report, saved, config, layout)
    position = layout.pack(parameters.values(), model.reference, len(data))
    start = saved.optimization.accepted_updates
    damping = config.lm.initial_damping
    seed = getattr(args, 'seed_checkpoint', None)
    checkpoint_path = args.resume_checkpoint if seed is None else seed
    resumed_phase = None
    if checkpoint_path is not None:
        checksum = args.resume_sha256 if seed is None else args.seed_sha256
        position, meta = load_checkpoint(checkpoint_path, expected_sha256=checksum,
            context=context, template=position, minimum_damping=config.lm.minimum_damping,
            maximum_damping=config.lm.maximum_damping, legacy_seed=seed is not None)
        resumed_phase = meta['details'].get('phase')
        if meta['iteration'] < start:
            raise ValueError('Checkpoint precedes the source fitting state')
        layout.commit(parameters, position)
        # No decode/re-encode of exported Euler angles or camera offsets.
        packed = layout.pack(parameters.values(), model.reference, len(data))
        if not (torch.equal(packed.identity,position.identity) and torch.equal(packed.local,position.local)):
            raise ValueError('Checkpoint restoration changed internal coordinates')
        _verify(parameters, require_periocular=seed is None and resumed_phase not in ('input', 'restoration'))
        values, stats = run.evaluate(model,data,parameters,least_squares=True)
        if not math.isclose(values.total,meta['objective'],rel_tol=0.,abs_tol=64*torch.finfo(torch.float64).eps):
            raise ValueError('Restored checkpoint objective differs beyond FP64 numerical tolerance')
        start, damping = meta['iteration'], meta['damping']
        report['seed_checkpoint_sha256' if seed is not None else 'resumed_checkpoint_sha256'] = checksum
    config = replace(config,lm=replace(config.lm,initial_damping=damping))
    parameters.config = config
    run.initial_objective = run.last_objective = values
    run.accepted_stats = stats
    run.stage_damping = damping
    report['start_iteration'] = start
    report['start_objective'] = values.total
    report['start_rms_px'] = stats.overall.rms_px
    report['start_damping'] = damping
    report['requested_updates'] = args.iterations
    report['checkpoint_seconds'] = 0.
    report['checkpoints'] = []
    write_json(args.output/'context.json',context)
    root = args.output/'checkpoints'; root.mkdir()
    linearizations = args.output/'linearizations'; linearizations.mkdir()
    restoration = args.output/'restoration'
    if config.periocular_reference is not None:
        restoration.mkdir()
        report['restoration_checkpoints'] = []
        write_json(args.output/'fit-config.json', config.to_dict())
        write_json(args.output/'observation-ids.json', list(parameters.observation_ids))

    def checkpoint(point,values,stats,damping,details):
        started = perf_counter()
        iteration = start + len(run.updates)
        dental,ocular = _verify(parameters, require_periocular=details.get('phase') != 'input')
        packed = layout.pack(parameters.values(),model.reference,len(data))
        if not (torch.equal(packed.identity,point.identity) and torch.equal(packed.local,point.local)):
            raise ValueError('Checkpoint point differs from committed internal coordinates')
        file = root/f'{iteration:06d}.npz'
        info = {'rms_px':stats.overall.rms_px,'dental':dental,'ocular':ocular,**details}
        checksum = save_checkpoint(file,packed,context=context,iteration=iteration,damping=damping,
                                   objective=values.total,details=info)
        report['checkpoints'].append({'iteration':iteration,'file':str(file.relative_to(args.output)),
            'sha256':checksum,'objective':values.total,'rms_px':stats.overall.rms_px,'damping':damping})
        # Incremental manifest, readable even if optimization is interrupted.
        # Each immutable NPZ also contains its complete metadata independently.
        write_json(args.output/f'checkpoint-{iteration:06d}.json',report['checkpoints'][-1])
        report['checkpoint_seconds'] += perf_counter()-started
        print(f'checkpoint {iteration} RMS={stats.overall.rms_px:.10g} damping={damping:.6g} SHA256={checksum}',flush=True)

    def record(stage,index,values,stats,norms):
        iteration = start+len(run.updates)
        entry = run.dental_trace['linearizations'][-1]
        if entry['accepted_updates'] != len(run.updates):
            raise ValueError('Linearization is not at the current checkpoint')
        # This is stationarity at the current state, not the previous step's QP.
        write_json(linearizations/f'{iteration:06d}.json',dict(entry,absolute_iteration=iteration,
            damping=run.linearizations[-1].damping,objective=values.total,rms_px=stats.overall.rms_px))
        print(f'{stage} iteration={iteration} RMS={stats.overall.rms_px:.10g} {norms}',flush=True)

    def on_accept(point,values,stats,damping,details):
        details = dict(details,origin_iteration=start+details['origin_iteration'],
                       trial=asdict(details['trial']))
        checkpoint(point,values,stats,damping,details)

    def on_restore(point, state, iteration, details):
        dental, ocular = _verify(parameters, require_periocular=False)
        objective, stats = run.evaluate(model, data, parameters, least_squares=True)
        path = restoration/f'{iteration:06d}.npz'
        info = {'phase': 'restoration', 'restoration_iteration': iteration, 'state_feasible': state.feasible,
                'dental': dental, 'ocular': ocular, 'rms_px': stats.overall.rms_px, 'step': details}
        checksum = save_checkpoint(path, point, context=context, iteration=start,
                                   damping=damping, objective=objective.total, details=info)
        entry = {'file': str(path.relative_to(args.output)), 'sha256': checksum, 'phase': 'restoration',
                 'iteration': iteration, 'feasible': state.feasible}
        report['restoration_checkpoints'].append(entry)
        write_json(restoration/f'{iteration:06d}.json', entry)

    input_phase = 'input' if config.periocular_reference is not None else None
    checkpoint(layout.pack(parameters.values(),model.reference,len(data)),values,stats,damping,
               {'origin':'loaded_checkpoint' if checkpoint_path is not None else 'archived_native_export',
                'phase': input_phase})
    try:
        values,stats,status,reason=fit_sqp_stage(model,data,parameters,config.stages[0],
            config.stages[0].groups,values,stats,run,record,on_accept=on_accept,
            on_restore=on_restore if config.periocular_reference is not None else None)
        report['solver_status'],report['solver_reason']=status,reason
        if config.periocular_reference is not None:
            measured = run.dental_trace.get('periocular_restoration', {})
            write_json(restoration/'restoration.json', measured)
            report['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated(model.reference.device)
            report['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(model.reference.device)
            if measured.get('status') != 'feasible':
                raise ValueError(f'Periocular restoration failed locally: {reason}')
        report['final_dental'],report['final_ocular']=_verify(parameters, exhaustive=config.periocular_reference is not None)
        report['final_objective']=values.total
        report['final_rms_px']=stats.overall.rms_px
        report['final_damping']=run.stage_damping
        report['final_iteration']=start+len(run.updates)
        if report['checkpoints'][-1]['iteration'] != report['final_iteration']:
            raise ValueError('Final state has no verified checkpoint')
        restorations = report.get('restoration_checkpoints', [])
        report['final_checkpoint'] = (restorations[-1] if restorations and not run.updates
                                      else report['checkpoints'][-1])
        last=run.dental_trace['linearizations'][-1] if run.dental_trace['linearizations'] else None
        report['final_kkt']=last if last is not None and last['accepted_updates']==len(run.updates) else None
        _export_native(args.output,model,parameters)
        if config.periocular_reference is not None:
            write_json(args.output/'final-kkt.json', report['final_kkt'])
            if status != 'converged':
                raise ValueError(f'Nonlinear SQP did not certify convergence: {status}: {reason}')
        # An exhausted 30-update budget is a completed continuation experiment,
        # not convergence. A shortfall is failure unless convergence was certified.
        if status!='converged' and (status!='budget_exhausted' or len(run.updates)!=args.iterations):
            raise ValueError(f'Continuation stopped: {status}: {reason}')
    finally:
        report['optimization']=optimization_record(run.diagnostics())
        report['trace']=run.dental_trace
        report['seconds']=run.seconds


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','model-file','audit','correspondences','release','images','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--device',required=True)
    parser.add_argument('--iterations',type=int,required=True)
    parser.add_argument('--resume-checkpoint',type=Path)
    parser.add_argument('--resume-sha256')
    parser.add_argument('--seed-checkpoint', type=Path)
    parser.add_argument('--seed-sha256')
    periocular_options(parser)
    args=parser.parse_args()
    check_periocular_options(parser, args)
    if (args.seed_checkpoint is None) != (args.seed_sha256 is None):
        parser.error('A seed requires both the legacy checkpoint and its SHA-256')
    if args.seed_checkpoint is not None and (args.resume_checkpoint is not None or args.periocular_reference is None):
        parser.error('A legacy seed is available only for a new nonlinear run')
    if args.iterations < 1:
        parser.error('Positive continuation iteration budget required')
    if (args.resume_checkpoint is None)!=(args.resume_sha256 is None):
        parser.error('Resume requires both checkpoint and its SHA-256')
    args.output.mkdir(parents=False,exist_ok=False)
    report={'kind':'real_sqp_continuation','bitwise_historical_replay':False,'legacy_commits':0,
            'saved_fit_sha256':digest(args.fit/'result.json'),'saved_parameters_sha256':digest(args.fit/'parameters.npz')}
    try:
        continuation(args,report)
    except (ValueError,RuntimeError,ArithmeticError,OSError) as error:
        report['status']='failed';report['error']=str(error)
        raise
    else:
        report['status']='completed'
    finally:
        write_json(args.output/'continuation.json',report)


if __name__=='__main__':
    main()
