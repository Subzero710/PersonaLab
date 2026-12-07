"""One SQP iteration from an authenticated real exported state, no legacy commit.

The legacy probe measures endpoint violations only; it is not a fallback or a
fitting method. The chart and camera offsets are reconstructed from the exported
native parameters, so the historical internal iterate is not bitwise replayed.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import math

import torch

from ..benchmark.model import load_benchmark_model
from ..benchmark.storage import digest_json, write_json
from ..facepoints_fit import load_inputs
from ..facepoints_inference import digest
from .dental_constraints import DentalConstraints, FEASIBILITY_RTOL
from .levenberg_marquardt import StageCoordinates, square_root_blocks, _candidate, _effective_step
from .monitoring import FitMeasurements, optimization_record
from .observations import prepare_observations
from .ocular_domain import OcularDomain
from .parameters import FittingParameters, TensorState, copy_camera
from .results import load_result
from .sqp import (BlockQR, dental_blocks, solve_qp, _scales, _exact_blocks,
                  _dental_values, _boundary_diagnostics, _is_feasible, fit_sqp_stage)


def _legacy_repair(factor, blocks, white, exact_slacks):
    """The former dental-only correction, used ONLY for an uncommitted probe."""
    rows,rhs=[],[]
    for k,slack in enumerate(exact_slacks):
        for j in (slack.flatten()<=0).nonzero().flatten().tolist():
            rows.append(factor.row(*blocks[k].row(j)))
            rhs.append(-slack.flatten()[j]+FEASIBILITY_RTOL*.01)
    if not rows:
        return white
    if len(rows)>white.numel():
        return None
    w=torch.stack(rows); target=torch.stack(rhs)
    u,s,vt=torch.linalg.svd(w,full_matrices=False)
    retain=s>torch.finfo(s.dtype).eps*max(w.shape)*s[0]
    if not bool(retain.any()):
        return None
    correction=vt[retain].mT@((u[:,retain].mT@target)/s[retain])
    if float((w@correction-target).abs().max())>1e-10 or not bool(torch.isfinite(correction).all()):
        return None
    if float(correction.norm())>float(white.norm()):
        return None
    return white+correction


@torch.no_grad()
def _probe_legacy(data, parameters, layout, position, report):
    """Inspect the former first damping trial, at all 32 fractions, no updates."""
    dental,ocular=parameters.dental,parameters.ocular
    base=parameters.values()
    system=square_root_blocks(data,parameters,layout,position)
    linear=dental.linearize(parameters,layout,position)
    blocks=dental_blocks(dental.metrics,linear)+ocular.linearize(parameters,layout,position)
    scales=_scales(system,blocks,parameters.config.lm.diagonal_floor)
    factor=BlockQR(system,scales,parameters.config.lm.initial_damping)
    white,_,active,_=solve_qp(factor,blocks)
    report['legacy_active_constraints']=len(active)
    from .dental_boundary_rows import pair_branch_snapshot, selected_dental_rows
    metric_key=('pair','upper','11-25','distance_over_mean_diameter')
    report['legacy_initial_neutral_11_25_branches']=pair_branch_snapshot(dental,parameters,layout,position,metric_key)
    index=dental.metrics.keys.index(metric_key)
    selective=selected_dental_rows(dental,parameters,layout,position,{(None,index,0),(0,index,0)})
    report['selected_vs_full_linearization']=[dict(view='neutral' if b.observation is None else parameters.observation_ids[b.observation],
        slack_difference=float((b.slack-(blocks[0].slack[index] if b.observation is None else blocks[2].slack[b.observation,index])).abs().max()),
        shared_max_abs_difference=float((b.shared[0]-(blocks[0].shared[index] if b.observation is None else blocks[2].shared[b.observation,index])).abs().max()),
        local_max_abs_difference=None if b.local is None else float((b.local[0]-blocks[2].local[b.observation,index]).abs().max())) for b in selective]
    def evaluate(w):
        point=_candidate(position,factor.step(w),None,None)
        proposed=layout.unpack(base,point)
        rows=dental.evaluate(parameters,proposed)
        return point,proposed,rows,_exact_blocks(ocular,parameters,proposed,blocks,_dental_values(dental.metrics,rows))
    for j in range(32):
        fraction=2.**(-j)
        row={'fraction':fraction,'trial':j+1}
        try:
            w=white*fraction
            point,proposed,rows,before=evaluate(w)
            row['neutral_11_25_branches_before']=pair_branch_snapshot(dental,parameters,layout,point,metric_key)
            after=before
            effective=_effective_step(position,point)
            predicted=[b.slack+b.motion(effective) for b in blocks]
            row['correction_status']='not_needed'
            if not dental.metrics.report(rows)['feasible']:
                corrected=_legacy_repair(factor,blocks,w,_dental_values(dental.metrics,rows))
                row['correction_status']='unavailable' if corrected is None else 'computed'
                if corrected is not None:
                    point,proposed,rows,after=evaluate(corrected)
            row['neutral_11_25_branches_after']=pair_branch_snapshot(dental,parameters,layout,point,metric_key)
            row['boundaries']=_boundary_diagnostics(blocks,predicted,before,after,dental,ocular,parameters.observation_ids)
            row['dental_before_feasible']=_is_feasible(before[:4])
            row['dental_after_feasible']=_is_feasible(after[:4])
            row['ocular_before_affine_feasible']=all(bool(b.slack.isfinite().all()&(b.slack>=0).all()) for b in before[4:])
            row['ocular_after_affine_feasible']=all(bool(b.slack.isfinite().all()&(b.slack>=0).all()) for b in after[4:])
            row['ocular_full']=ocular.report(parameters,proposed,full=True) if row['dental_after_feasible'] else None
        except (FloatingPointError,ValueError) as error:
            row['error']=str(error)
        report['legacy_probe'].append(row)
        print(f"legacy endpoint trial={j+1} fraction={fraction:.6g} dental={row.get('dental_after_feasible')} ocular={row.get('ocular_after_affine_feasible')}",flush=True)


def _tensor_state(state,model):
    return TensorState(*(model.tensor(getattr(state,name)) for name in ('identity','expression','rotations','translation')),
                       tuple(copy_camera(c,device=model.reference.device) for c in state.cameras))


@torch.no_grad()
def prepare_replay(args, report, *, iterations=1):
    model=load_benchmark_model(args.model_file,dtype=torch.float64,device=torch.device(args.device))
    saved=load_result(args.fit,model=model)
    if saved.final is None or saved.optimization is None or not saved.config.ocular_native_domain:
        raise ValueError('Replay requires the retained native ocular SQP state')
    if len(saved.observation_ids)!=9 or not saved.optimization.linearizations:
        raise ValueError('Expected the nine-view saved SQP fit and final linearization')
    last=saved.optimization.linearizations[-1]
    if last.stage_iteration!=saved.optimization.accepted_updates:
        raise ValueError('Last saved damping is not at the exported state')
    config=replace(saved.config,lm=replace(saved.config.lm,initial_damping=last.damping),
                   stages=(replace(saved.config.stages[0],iterations=iterations),))
    reference = getattr(args, 'periocular_reference', None)
    if getattr(args, 'periocular_contact_only', False):
        config = replace(config, periocular_contact_only=True,
                         periocular_restoration_iterations=args.restoration_iterations)
    elif reference is not None:
        config = replace(config, periocular_reference=str(reference),
                         periocular_reference_sha256=args.periocular_reference_sha256,
                         periocular_restoration_iterations=args.restoration_iterations)
    dental_path = getattr(args, 'dental_envelope', None)
    if dental_path is not None:
        config = replace(config, dental_envelope=str(dental_path))
    dataset,mapping,_,_=load_inputs(model,args.audit,args.correspondences,args.release,args.images)
    provenance=saved.runtime['input']
    for key,actual in [('dataset_sha256',digest(args.images)),('manifest_sha256',digest(args.audit/'manifest.json')),
                       ('uncertainty_sha256',digest(args.audit/'uncertainty_px.npz')),
                       ('correspondences_sha256',digest_json(mapping.to_record()))]:
        if provenance[key]!=actual:
            raise ValueError(f'Replay input differs from archived {key}')
    observations=dataset.select(saved.observation_ids)
    data=prepare_observations(observations,model.reference,config,model=model,correspondences=mapping)
    if not bool((data.counts==620).all()):
        raise ValueError('Replay must retain all 620 Facepoints per view')
    parameters=FittingParameters(model,data,_tensor_state(saved.initial,model),saved.selection,config,
                                 geometry=data.surface.sparse_geometry(model))
    target=_tensor_state(saved.final,model)
    layout=StageCoordinates.from_parameters(parameters,config.stages[0].groups)
    position=layout.pack(parameters.encode(target),model.reference,len(data))
    layout.commit(parameters,position)
    parameters.dental=DentalConstraints(model,config)
    parameters.ocular=OcularDomain(model)
    if config.periocular_enabled:
        from .periocular_domain import PeriocularDomain
        parameters.periocular = PeriocularDomain(model, config)
    reconstructed=parameters.state(0,len(data))
    report['reconstruction_max_absolute_error']={name:float((getattr(reconstructed,name)-getattr(target,name)).abs().max())
                                              for name in ('identity','expression','rotations','translation')}
    for name in ('translation','focal_length','rotation','principal_point'):
        report['reconstruction_max_absolute_error']['camera_'+name]=max(float((getattr(a,name)-getattr(b,name)).abs().max())
            for a,b in zip(reconstructed.cameras,target.cameras,strict=True))
    eps=64*torch.finfo(torch.float64).eps
    for name in ('identity','expression','rotations','translation'):
        if report['reconstruction_max_absolute_error'][name]>eps*max(1.,float(getattr(target,name).abs().max())):
            raise ValueError(f'Export round-trip differs for native {name}')
    for name in ('translation','focal_length','rotation','principal_point'):
        if report['reconstruction_max_absolute_error']['camera_'+name]>eps*max(1.,*(float(getattr(c,name).abs().max()) for c in target.cameras)):
            raise ValueError(f'Export round-trip differs for camera {name}')
    report['saved_damping']=last.damping
    report['saved_stationarity']=last.scaled_gradient_norm
    report['observations']=list(saved.observation_ids)
    report['points_per_view']=620
    report['input_hashes']={k:provenance[k] for k in ('dataset_sha256','manifest_sha256','uncertainty_sha256','correspondences_sha256')}
    report['initial_dental']=parameters.dental.report(parameters,parameters.values())
    report['initial_ocular']=parameters.ocular.report(parameters,parameters.values(),full=True)
    if not (report['initial_dental']['all']['feasible'] and report['initial_dental']['compact']['feasible']
            and report['initial_ocular']['feasible']):
        raise ValueError('Export round-trip is not feasible; no projection or repair of the saved start')
    run=FitMeasurements(model.reference.device,trial_progress=lambda t: print(f"new trial={t.trial} damping={t.damping:.6g} reason={t.reason}",flush=True))
    run.dental_trace={'linearizations':[],'accepted':[]}
    values,stats=run.evaluate(model,data,parameters,least_squares=True)
    run.initial_objective=run.last_objective=values
    run.accepted_stats=stats
    original=saved.optimization.final_objective.total
    report['archived_objective']=original
    report['reconstructed_objective']=values.total
    report['objective_difference']=values.total-original
    if not math.isclose(values.total,original,rel_tol=0.,abs_tol=64*torch.finfo(torch.float64).eps):
        raise ValueError('Reconstructed objective differs beyond FP64 numerical tolerance')
    return model, saved, config, data, parameters, layout, run, values, stats


@torch.no_grad()
def replay(args, report):
    model, saved, config, data, parameters, layout, run, values, stats = prepare_replay(args, report)
    if not config.periocular_enabled:
        report['legacy_probe']=[]
        _probe_legacy(data,parameters,layout,layout.pack(parameters.values(),model.reference,len(data)),report)
    def record(stage,index,values,stats,norms):
        print(f"new {stage} iteration={index} objective={values.total:.12g} {norms}",flush=True)
    try:
        values,stats,status,reason=fit_sqp_stage(model,data,parameters,config.stages[0],config.stages[0].groups,values,stats,run,record)
        report['new_status']=status
        report['new_reason']=reason
        report['new_final_dental']=parameters.dental.report(parameters,parameters.values())
        report['new_final_ocular']=parameters.ocular.report(parameters,parameters.values(),full=True)
        report['new_final_objective']=values.total
        report['new_final_rms_px']=stats.overall.rms_px
        report['new_final_damping']=run.stage_damping
        if not (report['new_final_dental']['all']['feasible'] and report['new_final_dental']['compact']['feasible']
                and report['new_final_ocular']['feasible']):
            raise ValueError('New final state fails independent native geometry verification')
        if config.periocular_enabled:
            snapshot = parameters.periocular.snapshot(parameters, parameters.values(), exhaustive=True)
            report['new_final_periocular'] = parameters.periocular.report(snapshot, parameters.observation_ids)
            if not snapshot.feasible:
                raise ValueError(f'Nonlinear replay finished outside its domain: {reason}')
        if len(run.updates)!=1 and status!='converged':
            raise ValueError('New SQP did not accept a replay step')
    finally:
        report['new_optimization']=optimization_record(run.diagnostics())
        report['new_trace']=run.dental_trace
        report['new_seconds']=run.seconds


def periocular_options(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--periocular-reference', type=Path)
    mode.add_argument('--periocular-contact-only', action='store_true',
                      help='Strict skin/globe contact without empirical shape bounds or exceptions')
    parser.add_argument('--periocular-reference-sha256')
    parser.add_argument('--restoration-iterations', type=int, default=60)
    parser.add_argument('--dental-envelope', type=Path,
                        help='Location of the original SHA-256 pinned dental envelope')


def check_periocular_options(parser, args):
    if args.periocular_contact_only and (args.periocular_reference is not None
                                         or args.periocular_reference_sha256 is not None):
        parser.error('Strict contact does not accept a reference or reference SHA-256')
    if (args.periocular_reference is None) != (args.periocular_reference_sha256 is None):
        parser.error('Supply both the reviewed periocular reference and its SHA-256')
    if (args.periocular_contact_only or args.periocular_reference is not None) and torch.device(args.device).type != 'cuda':
        parser.error('Nonlinear periocular fitting requires CUDA')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','model-file','audit','correspondences','release','images','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--device',required=True)
    periocular_options(parser)
    args=parser.parse_args()
    check_periocular_options(parser, args)
    if args.output.exists():
        raise FileExistsError(args.output)
    report={'kind':'one_iteration_real_sqp_boundary_replay','bitwise_historical_replay':False,'legacy_commits':0,
            'saved_fit_sha256':digest(args.fit/'result.json'),'saved_parameters_sha256':digest(args.fit/'parameters.npz')}
    try:
        replay(args,report)
    except (ValueError,RuntimeError,ArithmeticError,OSError) as error:
        report['status']='failed';report['error']=str(error)
        raise
    else:
        report['status']='completed'
    finally:
        write_json(args.output,report)


if __name__=='__main__':
    main()
