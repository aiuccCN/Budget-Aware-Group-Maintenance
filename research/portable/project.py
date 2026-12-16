"""Read-only path adapter for the privately held simulator. No site path is stored here."""
import json
import sys
from pathlib import Path


def load_project(core,catalog,roots,verify):
    if set(roots)!=set(catalog['modules']):
        raise ValueError('Use the six directory labels shown in roots.example.json')
    verify(core,catalog['full'],'engine')
    for label,files in catalog['modules'].items():
        verify(roots[label],files,label)
    # Always use the checked sources rather than an earlier cached bytecode file.
    sys.dont_write_bytecode=True
    sys.pycache_prefix=str(Path(__file__).resolve().parent/'_unused_bytecode')
    rel,fit,operator=roots['relations'],roots['fit'],roots['operator']
    sys.path[:0]=[str(p) for p in (core,rel,fit,operator,operator/'c4')]
    import guard_c5_v004 as guard
    guard.V005_SNAP=roots['basis']
    guard.V006_ROOT=rel
    guard.V011_C4=fit
    guard.V014_C4=operator/'c4'
    guard.UPSTREAM_FROZEN_ASSETS={
        'ch4_frozen_operator_pt':operator/'c4/models/c4_v014_operator_frozen.pt',
        'ch4_local_relation_gates_151':fit/'cache_refit/relation_gates_151_w1000.json',
        'ch4_v006_config':rel/'configs/c4_final_v006.json',
    }
    # Resolve the explicitly checked modules before the legacy operator can add old paths.
    import c4v011_fit as fit_module
    import v014_common.guard as old_guard
    import c34.full_protocol as protocol
    import c34.c4_relations as relations
    fit_module.V5_BASIS=roots['basis']
    previous=list(sys.path)
    try:
        import c4v014_operator as operator_module
    finally:
        sys.path[:]=previous
    for module,expected in [(fit_module,fit/'c4v011_fit.py'),(operator_module,operator/'c4/c4v014_operator.py'),
                            (old_guard,operator/'v014_common/guard.py'),(protocol,rel/'c34/full_protocol.py'),
                            (relations,rel/'c34/c4_relations.py')]:
        if Path(module.__file__).resolve()!=expected.resolve():
            raise ImportError(f'Wrong source selected for {module.__name__}')
    original_config=protocol.load_config
    def local_config(path):
        cfg=original_config(path)
        # Replace path fields in a private in-memory copy and keep the original asset digests.
        f=rel/'health_libraries/pressure_v3_001/c2_assets_p5.json'
        coupled=json.loads(f.read_text('utf-8-sig'))['assets']['coupled']
        relocated={'sha256':{}}
        for name,directory,filename in [('eos','tables','original_eos_tables.json'),
                                        ('native_parameters','tables','parameters.json'),
                                        ('decoder_module','decoder','coupled_readout.py')]:
            checksum=coupled['sha256'][coupled[name]]
            if checksum!=catalog['modules'][directory][filename]:
                raise ValueError('Original asset registry differs from the local audit')
            relocated[name]=str(roots[directory]/filename)
            relocated['sha256'][relocated[name]]=checksum
        cfg['assets_manifest']={'assets':{'coupled':relocated}}
        return cfg
    protocol.load_config=local_config
    import c5_v004_metrics_and_baselines as module
    import c5_v004_static_planner_milp as solver
    import c5_v004_env_and_inheritance as env
    module.generate_episode_suite_v4=env.generate_episode_suite_v4
    module.torch.set_num_threads(1)
    return module,solver
