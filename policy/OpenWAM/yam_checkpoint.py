"""CPU-only deployment contract; no experiment manifests or committee dependencies."""
from pathlib import Path
import subprocess

import yaml


def inspect_checkpoint(root, filename, task=None):
    root = Path(root).expanduser().resolve(strict=True)
    if not filename or Path(filename).name != filename or not filename.endswith('.safetensors'):
        raise ValueError('checkpoint_file must explicitly name a .safetensors file in checkpoint')
    for name in ('config.yaml', filename):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    cfg = yaml.safe_load((root / 'config.yaml').read_text())
    dl = cfg['dataloader']
    reader = dl.get('type')
    if reader not in ('gm1k', 'yam_mcap'):
        raise ValueError('YAM deployment requires a gm1k or yam_mcap training contract')
    tasks = dl.get('tasks')
    if task is None and isinstance(tasks, list) and len(tasks) == 1:
        task = tasks[0]
    prompts = dl.get('task_instructions') if reader == 'gm1k' else dl.get('task_prompts')
    if not task or (tasks is not None and task not in tasks) or not isinstance(prompts, dict):
        raise ValueError('Select a task present in the saved training task selection')
    prompt = prompts.get(task)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('Missing saved training instruction for selected task')
    mode = dl.get('action_mode', 'eef')
    unified = dl.get('unify_action', False)
    if mode != 'eef':
        raise ValueError('YAM OpenWAM requires absolute eef20, optionally unified80')
    dimension = 80 if unified else 20
    arch = cfg['model'].get('architecture', {})
    for key in ('action_dim', 'state_dim'):
        saved = dl.get(key, arch.get(key))
        if saved != dimension or (key in arch and arch[key] != dimension):
            raise ValueError(f'Incompatible {key}: expected {dimension}')
    if unified and dl.get('unify_action_map') != ['0-9', '34-43']:
        raise ValueError('Unsupported unified YAM action mapping')
    if dl.get('camera_layout', ['main', 'left', 'right']) != ['main', 'left', 'right']:
        raise ValueError('Unsupported YAM camera layout')
    if dl.get('eef_site', 'grasp') != 'grasp' or dl.get('fps', 30) != 30:
        raise ValueError('YAM deployment requires grasp at 30 Hz')
    if dl.get('arm_channel_map', {}):
        raise ValueError('Nonidentity arm channel mapping requires a dedicated adapter')
    frames = dl.get('num_frames', 33)
    stride = dl.get('video_sample_stride', dl.get('video_stride', 4))
    if type(frames) is not int or frames < 2 or type(stride) is not int or stride < 1:
        raise ValueError('Invalid saved action/video window')
    if dl.get('normalize_mode') not in (None, 'none', 'None', ''):
        if not (root / 'normalization_stats.npy').is_file():
            raise FileNotFoundError(root / 'normalization_stats.npy')
    tokenizer = cfg['model'].get('video_backbone', {}).get('tokenizer', {})
    subdir = tokenizer.get('subdir') if isinstance(tokenizer, dict) else None
    if subdir:
        path = Path(subdir)
        if path.is_absolute() or '..' in path.parts or not (root / path).is_dir():
            raise ValueError('Checkpoint-local tokenizer directory is missing or invalid')
    return dict(checkpoint=str(root / filename), checkpoint_file=filename,
                checkpoint_dir=str(root), task=task, instruction=prompt, reader=reader,
                action_space='absolute_eef20', action_type='ee', action_horizon=frames-1,
                num_frames=frames, video_num_frames=(frames-1)//stride+1,
                height=dl.get('height', 384), width=dl.get('width', 320),
                multiview=dl.get('multiview', True), frequency=30,
                coordinate_frame='arm_base', end_effector='grasp',
                normalization=str(root / 'normalization_stats.npy'))


def source_info(root):
    root = Path(root).expanduser().resolve(strict=True)
    if not (root / 'openwam/deploy/model_loader.py').is_file():
        raise ValueError('openwam_root must contain the compatible OpenWAM deployment source')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    return dict(openwam_root=str(root), model_commit=git('rev-parse', 'HEAD'),
                model_source_dirty=bool(git('status', '--porcelain', '--untracked-files=no')))


def deployment_metadata(config):
    """Optional RDP binding, supplied together for the selected weight/stats version."""
    train = config.get('train_config_name')
    repo = config.get('repo_id')
    if train is None and repo is None:
        return {}
    if any(not isinstance(value, str) or not value.strip() for value in (train, repo)):
        raise ValueError('train_config_name and repo_id must both be nonempty strings')
    return dict(train_config=train.strip(), repo_id=repo.strip())
