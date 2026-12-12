import os
import time
from modules import shared, errors, sd_models, sd_models_compile, files_cache
from modules.concurrency import get_executor
from modules.logger import log
from modules.lora import network, lora_overrides, lora_convert, lora_diffusers
from modules.lora import lora_common as l


lora_cache = {}
available_networks = {}
available_network_aliases = {}
forbidden_network_aliases = {}
available_network_hash_lookup = {}
dump_lora_keys = os.environ.get('SD_LORA_DUMP', None) is not None
exclude_errors = [
    "'ChronoEditTransformer3DModel'",
]

def lora_dump(lora, dct):
    import tempfile
    sd_model = getattr(shared.sd_model, "pipe", shared.sd_model)
    ty = shared.sd_model_type
    cn = sd_model.__class__.__name__
    log.trace(f'LoRA dump: type={ty} model={cn} fn="{lora}"')
    bn = os.path.splitext(os.path.basename(lora))[0]
    fn = os.path.join(tempfile.gettempdir(), f'LoRA-{ty}-{cn}-{bn}.txt')
    with open(fn, 'w', encoding='utf8') as f:
        keys = sorted(dct.keys())
        log.trace(f'LoRA dump: type=LoRA fn="{fn}" keys={len(keys)}')
        for line in keys:
            f.write(line + "\n")
    fn = os.path.join(tempfile.gettempdir(), f'Model-{ty}-{cn}.txt')
    with open(fn, 'w', encoding='utf8') as f:
        keys = getattr(shared.sd_model, 'network_layer_mapping', {}).keys() # the stamping writes the mapping on the outer model
        log.trace(f'LoRA dump: type=Mapping fn="{fn}" keys={len(keys)}')
        for line in keys:
            f.write(line + "\n")


def load_safetensors(name, network_on_disk: network.NetworkOnDisk) -> network.Network | None:
    if not shared.sd_loaded:
        return None
    sd_model = getattr(shared.sd_model, "pipe", shared.sd_model)

    # cached
    stamp = lora_diffusers.file_stamp(network_on_disk.filename)
    cached = lora_cache.get(name, None)
    if cached is not None and getattr(cached, 'stamp', stamp) != stamp: # the file was replaced under its name since it was read
        lora_cache.pop(name, None)
        cached = None
    if cached is not None:
        if l.debug:
            log.trace(f'LoRA: load name="{name}" fn="{network_on_disk.filename}" cache=True')
        return cached.clone()

    if dump_lora_keys:
        lora_convert.assign_network_names_to_compvis_modules(sd_model)
        lora_dump(network_on_disk.filename, sd_models.read_state_dict(network_on_disk.filename, what='network'))

    native_module = lora_overrides.NATIVE_DISPATCH.get(shared.sd_model_type)
    if l.debug:
        log.trace(f'LoRA: load name="{name}" fn="{network_on_disk.filename}" native={native_module}')
    if native_module is None:
        log.error(f'Network load: type=LoRA name="{name}" arch={shared.sd_model_type} native loader=none')
        return None
    import importlib
    mod = importlib.import_module(native_module)
    net = mod.try_load(name, network_on_disk, shared.opts.extra_networks_default_multiplier)
    if net is None:
        return None
    net.stamp = stamp
    lora_cache[name] = net # the cache keeps the loaded file as a template; every reference gets a clone of it
    return net.clone()


def maybe_recompile_model(names, te_multipliers):
    sd_model = getattr(shared.sd_model, "pipe", shared.sd_model)
    recompile_model = False
    skip_lora_load = False
    if shared.compiled_model_state is not None and shared.compiled_model_state.is_compiled:
        if len(names) == len(shared.compiled_model_state.lora_model):
            for i, name in enumerate(names):
                if shared.compiled_model_state.lora_model[
                    i] != f"{name}:{te_multipliers[i] if te_multipliers else shared.opts.extra_networks_default_multiplier}":
                    recompile_model = True
                    shared.compiled_model_state.lora_model = []
                    break
            if not recompile_model:
                skip_lora_load = True
                if len(l.loaded_networks) > 0 and l.debug:
                    log.trace('LoRA: recompile required, skip loading')
                return recompile_model, skip_lora_load
        else:
            recompile_model = True
            shared.compiled_model_state.lora_model = []
    if l.debug:
        log.trace(f'LoRA recompile check: task={sd_models.get_diffusers_task(shared.sd_model)} recompile={recompile_model} load={skip_lora_load}')
    if recompile_model:
        current_task = sd_models.get_diffusers_task(shared.sd_model)
        log.debug(f'Compile: task={current_task} force model reload')
        backup_cuda_compile = shared.opts.cuda_compile
        backup_scheduler = getattr(sd_model, "scheduler", None)
        backup_loaded_loras = getattr(sd_model, "loaded_loras", None) # reload below replaces shared.sd_model with a new pipe object
        sd_models.unload_model_weights(op='model')
        shared.opts.cuda_compile = ['LoRA'] # if its empty, it will be overridden by set_openvino_overrides() to ['Model'] which is not what we want
        sd_models.reload_model_weights(op='model')
        shared.sd_model = sd_models.set_diffuser_pipe(shared.sd_model, current_task)
        shared.opts.cuda_compile = backup_cuda_compile
        new_sd_model = getattr(shared.sd_model, "pipe", shared.sd_model) # scheduler/cache must be reapplied to the new object, not the discarded one
        if backup_scheduler is not None:
            new_sd_model.scheduler = backup_scheduler
        if backup_loaded_loras is not None:
            new_sd_model.loaded_loras = backup_loaded_loras
        from modules import processing_diffusers # pylint: disable=import-outside-toplevel
        processing_diffusers.orig_pipeline = shared.sd_model # otherwise process_diffusers() restores the pre-recompile pipeline once generation ends
    return recompile_model, skip_lora_load


def read_network(filename):
    """Entry for one network file, None when it cannot be read; reads the file's metadata and hash, so a folder scan runs it in parallel."""
    if not os.path.isfile(filename):
        return None
    name = os.path.splitext(os.path.basename(filename))[0]
    name = name.replace('.', '_')
    try:
        return network.NetworkOnDisk(name, filename)
    except Exception as e: # OSError such as FileNotFoundError and PermissionError, or a file that is not a network
        log.error(f'LoRA: filename="{filename}" {e}')
        return None


def add_network(filename, entry=None):
    """Register one network file in the available-network tables."""
    if entry is None:
        entry = read_network(filename)
    if entry is None:
        return
    try:
        available_networks[entry.name] = entry
        if entry.alias in available_network_aliases:
            forbidden_network_aliases[entry.alias.lower()] = 1
        available_network_aliases[entry.name] = entry
        if entry.fullname != entry.name:
            available_network_aliases[entry.fullname] = entry
        # entry.name mangles dots to underscores for legacy reasons and entry.fullname
        # carries any subfolder prefix, so neither matches when the user types the file's
        # natural basename. setdefault avoids clobbering an explicit primary entry when
        # two files in different subfolders share a basename.
        basename_alias = os.path.splitext(os.path.basename(filename))[0]
        if basename_alias and basename_alias not in (entry.name, entry.fullname):
            available_network_aliases.setdefault(basename_alias, entry)
        if entry.shorthash:
            available_network_hash_lookup[entry.shorthash] = entry
    except OSError as e: # should catch FileNotFoundError and PermissionError etc.
        log.error(f'LoRA: filename="{filename}" {e}')


def list_available_networks():
    t0 = time.time()
    available_networks.clear()
    available_network_aliases.clear()
    forbidden_network_aliases.clear()
    available_network_hash_lookup.clear()
    forbidden_network_aliases.update({"none": 1, "Addams": 1})
    if not os.path.exists(shared.cmd_opts.lora_dir):
        log.warning(f'LoRA directory not found: path="{shared.cmd_opts.lora_dir}"')

    candidates = sorted(files_cache.list_files(shared.cmd_opts.lora_dir, ext_filter=[".pt", ".ckpt", ".safetensors"]))
    with get_executor(max_workers=shared.max_workers) as executor:
        entries = list(executor.map(read_network, candidates))
    for fn, entry in zip(candidates, entries, strict=True): # in path order: of two files with the same name in different folders the same one is listed on every scan
        add_network(fn, entry)
    t1 = time.time()
    l.timer.list = t1 - t0
    log.info(f'Available LoRAs: path="{shared.cmd_opts.lora_dir}" items={len(available_networks)} folders={len(forbidden_network_aliases)} time={t1 - t0:.2f}')
    return available_networks


def network_download(name):
    from huggingface_hub import hf_hub_download
    if os.path.exists(name):
        return network.NetworkOnDisk(name, name)
    parts = name.split('/')
    if len(parts) >= 5 and parts[1] == 'huggingface.co':
        repo_id = f'{parts[2]}/{parts[3]}'
        filename = '/'.join(parts[4:])
        fn = hf_hub_download(repo_id=repo_id, filename=filename, cache_dir=shared.opts.hfcache_dir, local_files_only=shared.opts.offline_mode)
        return network.NetworkOnDisk(name, fn)
    return None


def networks_changed():
    """True when the files in the LoRA folder are not the files in the available-network tables, so a scan can find something new."""
    on_disk = set(files_cache.list_files(shared.cmd_opts.lora_dir, ext_filter=[".pt", ".ckpt", ".safetensors"])) # folder listings are cached and read again when a folder changes
    known = {entry.filename for entry in list(available_network_aliases.values())}
    return on_disk != known


def find_networks(names):
    """Entries of the LoRA folder for the names, None for a name that is not in it; the folder is read again when its files changed."""
    networks_on_disk: list[network.NetworkOnDisk] = [available_network_aliases.get(name, None) for name in names]
    if any(x is None for x in networks_on_disk) and networks_changed(): # a name that is not a file in the folder, or a file path, stays unknown however often the folder is read
        list_available_networks()
        networks_on_disk: list[network.NetworkOnDisk] = [available_network_aliases.get(name, None) for name in names]
    return networks_on_disk


def missing_networks(names):
    """Names that neither the LoRA folder nor a local file path provides now. A hub path never counts: it is fetched when it loads."""
    return [name for name, found in zip(names, find_networks(names), strict=False) if found is None and not (name.startswith('/') and (os.path.exists(name) or name.split('/')[1:2] == ['huggingface.co']))]


def file_stamps(names):
    """Stamp of each name's file as the LoRA folder tables or a local path give it now, without reading the folder: part of the diffusers method's applied set, so a file that was completed or replaced is loaded again."""
    found = [available_network_aliases.get(name, None) for name in names]
    return [lora_diffusers.file_stamp(entry.filename if entry is not None else name) if entry is not None or name.startswith('/') else '' for name, entry in zip(names, found, strict=False)]


def gather_networks(names):
    networks_on_disk = find_networks(names)
    for i in range(len(names)):
        if names[i].startswith('/'):
            networks_on_disk[i] = network_download(names[i])
    return networks_on_disk


def network_load(names, te_multipliers=None, unet_multipliers=None, dyn_dims=None, lora_modules=None, block_specs=None, activate=True):
    networks_on_disk = gather_networks(names)
    failed_to_load_networks = []
    recompile_model, skip_lora_load = maybe_recompile_model(names, te_multipliers)
    sd_model = getattr(shared.sd_model, "pipe", shared.sd_model)

    l.loaded_networks.clear()
    lora_diffusers.diffuser_loaded.clear()
    lora_diffusers.diffuser_scales.clear()
    t0 = time.time()
    templated = set() # names whose network this request clones from the template cache

    for i, (network_on_disk, name) in enumerate(zip(networks_on_disk, names, strict=False)):
        net = None
        if network_on_disk is not None:
            shorthash = getattr(network_on_disk, 'shorthash', '').lower()
            if l.debug:
                log.trace(f'LoRA: name="{name}" fn="{network_on_disk.filename}" hash="{shorthash}" cached={name in lora_cache}')
            try:
                lora_scale = te_multipliers[i] if te_multipliers else shared.opts.extra_networks_default_multiplier
                lora_module = lora_modules[i] if lora_modules and len(lora_modules) > i else None
                if recompile_model and shared.compiled_model_state is not None:
                    shared.compiled_model_state.lora_model.append(f"{name}:{lora_scale}")
                lora_method, lora_method_reason = lora_overrides.get_method(shorthash)
                if lora_method == 'diffusers':
                    net = lora_diffusers.load_diffusers(name, network_on_disk, lora_scale, lora_module, reason=lora_method_reason)
                elif lora_method == 'nunchaku':
                    pass # handled directly from extra_networks_lora.load_nunchaku
                else:
                    net = load_safetensors(name, network_on_disk)
                    templated.add(name)
                if net is not None:
                    net.mentioned_name = name
                    repeat = names[:i].count(name)
                    net.key = name if repeat == 0 else f'{name}#{repeat + 1}'
                    network_on_disk.read_hash()
            except Exception as e:
                log.error(f'Network load: type=LoRA file="{network_on_disk.filename}" {e}')
                if l.debug:
                    errors.display(e, 'LoRA')
                continue
        if net is None:
            failed_to_load_networks.append(name)
            lora_ver = network_on_disk.sd_version if network_on_disk is not None else None
            if lora_ver is None or len(lora_ver) == 0:
                lora_ver = "unknown"
            log.error(f'Network load: type=LoRA name="{name}" detected={lora_ver} not loaded')
            continue
        if hasattr(sd_model, 'embedding_db'):
            sd_model.embedding_db.load_diffusers_embedding(None, net.bundle_embeddings)
        net.pending_config = { # staged, not assigned: cached nets are shared objects and network_deactivate must still see the multipliers that were applied
            'te': te_multipliers[i] if te_multipliers else shared.opts.extra_networks_default_multiplier,
            'unet': unet_multipliers[i] if unet_multipliers else shared.opts.extra_networks_default_multiplier,
            'dyn': dyn_dims[i] if dyn_dims else None, # a multiplier is not a rank; float dyn_dim crashes every consumer that slices with it
            'blocks': block_specs[i] if block_specs and len(block_specs) > i else None,
            'components': tuple(lora_modules[i]) if lora_modules and len(lora_modules) > i and lora_modules[i] else None,
        }
        l.loaded_networks.append(net)

    # a loaded clone shares its template's tensors, so trimming the template frees nothing and only makes the next generation read the file again
    in_use = templated.intersection(n.mentioned_name for n in l.loaded_networks) if shared.opts.lora_in_memory_limit > 0 and not shared.opts.lora_force_reload else set()
    for name in [name for name in lora_cache if name not in in_use]:
        if len(lora_cache) <= shared.opts.lora_in_memory_limit:
            break
        lora_cache.pop(name, None)

    if not skip_lora_load and len(lora_diffusers.diffuser_loaded) > 0:
        log.debug(f'Network load: type=LoRA loaded={lora_diffusers.diffuser_loaded} available={sd_model.get_list_adapters()} active={sd_model.get_active_adapters()} scales={lora_diffusers.diffuser_scales}')
        try:
            t1 = time.time()
            if l.debug:
                log.trace(f'LoRA: list={sd_model.get_list_adapters()}')
                log.trace(f'LoRA: active={sd_model.get_active_adapters()}')
            lora_diffusers.unfuse_changed(sd_model) # before set_adapters changes the strength the fused adapters are subtracted at
            sd_model.set_adapters(adapter_names=lora_diffusers.diffuser_loaded, adapter_weights=lora_diffusers.diffuser_scales)
            sd_model.enable_lora() # set_adapters does not clear the disabled flag left by a prior removal
        except Exception as e:
            if str(e) not in exclude_errors:
                log.error(f'Network load: type=LoRA action=strength {str(e)}')
            if l.debug:
                errors.display(e, 'LoRA')
        try:
            if shared.opts.lora_fuse_diffusers and not lora_overrides.disable_fuse():
                sd_model.fuse_lora(adapter_names=lora_diffusers.diffuser_loaded, lora_scale=1.0, fuse_unet=True, fuse_text_encoder=True) # diffusers with fuse uses fixed scale since later apply does the scaling
                lora_diffusers.diffuser_fused.update(zip(lora_diffusers.diffuser_loaded, lora_diffusers.diffuser_scales, strict=False))
                # sd_model.unload_lora_weights() # optionally unload fused lora as we dont need it, but it may cause issues with some models
            l.timer.activate += time.time() - t1
        except Exception as e:
            log.error(f'Network load: type=LoRA action=fuse {str(e)}')
            if l.debug:
                errors.display(e, 'LoRA')
        shared.sd_model = sd_models.apply_balanced_offload(shared.sd_model, force=True, silent=True) # some layers may end up on cpu without hook

    # Activate native modules loaded via diffusers path (e.g., LoKR on Flux2)
    # Also restore backed-up weights when previously active native modules are removed
    # Callers that run their own deactivate/activate sequence pass activate=False
    from modules.lora import networks
    native_nets = [net for net in l.loaded_networks if len(net.bound()) > 0]
    if activate and (native_nets or networks.native_active):
        networks.network_activate()

    if len(l.loaded_networks) > 0 and l.debug:
        log.trace(f'LoRA: loaded={[n.name for n in l.loaded_networks]} cache={list(lora_cache)} fuse={lora_overrides.fuse_native()}:{shared.opts.lora_fuse_diffusers}')

    if recompile_model:
        log.info("Network load: type=LoRA model recompile required")
        if shared.compiled_model_state is not None:
            backup_lora_model = shared.compiled_model_state.lora_model
        else:
            backup_lora_model = []
        if 'Model' in shared.opts.cuda_compile:
            sd_model = sd_models_compile.compile_diffusers(sd_model)
        if shared.compiled_model_state is not None:
            shared.compiled_model_state.lora_model = backup_lora_model

    l.timer.load = time.time() - t0
