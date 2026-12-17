#!/usr/bin/env python3

# Builds the AMD GPU (HIP/ROCm) release artifacts on Linux x86_64 and Windows x64 and
# checks them: Python wheels for each given Python and an archive with the catboost
# executable and the HIP runtime libraries it needs. Run from the CatBoost source tree root.
#
#   build_rocm_release.py configure --rocm-root <dir> --build-dir <dir> --python <python>
#   build_rocm_release.py wheels    --build-dir <dir> --python <python> [--python <python> ...] --out-dir <dir>
#   build_rocm_release.py cli       --rocm-root <dir> --build-dir <dir> --out-dir <dir> [--extra-licenses <dir>]
#   build_rocm_release.py check     --plat-name <tag> [--rocm-root <dir>] [--allow-vc-redist] <artifact>...
#   build_rocm_release.py smoke     --archive <archive> --work-dir <dir> [--data-dir <dir>] [--reference-test-error <file>] [--gpu-ram-part <part>]
#
# The ROCm release is taken from the toolchain: configure records it in the build
# tree, the wheels carry it and the port revision (catboost/_rocm_revision.py) as a
# local version label (1.2.10+rocm10.2.amd0) and a dependency on the matching ROCm
# Python packages, and the archive is named after the same version.
#
# The archive's licenses/ folder holds the ROCm SDK's NOTICES.txt and the license
# folder of each bundled ROCm component. --extra-licenses names a directory with one
# folder per bundled library whose license text the SDK does not ship. For each folder
# <name>, if the SDK has share/doc/<name> or lib/rocm_sysdeps/share/doc/<name>, the
# SDK's folder is copied into licenses/ instead; otherwise the given folder is copied
# unchanged. A name already in licenses/ is never overwritten.
#
# Needs: the ROCm SDK (TheRock Python packages: rocm[libraries,devel] and the
# rocm-sdk-device-* packages of all targets), cmake < 4, ninja, conan 2 and a JDK
# for configure; per Python numpy < 3, cython ~= 3.0.10, setuptools, wheel and
# setup.py's setup_requires (conan, jupyterlab < 3.6); the widget built once
# (setup.py build_widget); auditwheel and pyelftools for check.
#
# On Windows the build uses the SDK's clang-cl for C, C++ and HIP and needs
# cmake >= 4.3 (CMake's HIP support for clang-cl) and the Visual Studio 2022 x64
# build environment (an "x64 Native Tools Command Prompt for VS 2022"); check
# and smoke need nothing beyond the SDK. The archive is a .zip with the DLLs next
# to catboost.exe. The Windows SDK ships no license text for some components it
# installs (for example hip and rocm_kpack) and no NOTICES.txt: cli then takes
# the <component> folder and NOTICES.txt from --extra-licenses, and stops when
# one is in neither place. The Visual C++ runtime DLLs (vcruntime*, msvcp*) are
# not system DLLs: cli names the ones the archive needs and does not bundle, and
# check fails for each one a binary imports that is not shipped beside it
# (for a wheel, vcruntime140.dll and vcruntime140_1.dll come with python.org's
# CPython). The archive's documented prerequisite is the Microsoft Visual C++
# 2015-2022 Redistributable (x64), whose DLLs the bundled amd_comgr.dll and
# rocm_kpack.dll import; check --allow-vc-redist accepts exactly those DLLs in an
# archive. smoke fails unless every DLL in the archive is the copy loaded.

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile


SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PYTHON_PACKAGE_DIR = os.path.join(SRC_ROOT, 'catboost', 'python-package')
ROCM_BUILD_MARKER = os.path.join('catboost', 'python-package', 'catboost', '_rocm_build.txt')
IS_WINDOWS = sys.platform == 'win32'
CLI_TARGET = os.path.join('catboost', 'app', 'catboost.exe' if IS_WINDOWS else 'catboost')
DEFAULT_PLAT_NAME = 'win_amd64' if IS_WINDOWS else 'manylinux_2_28_x86_64'
# The dynamic loader, which auditwheel's library whitelist leaves out.
LOADER = 'ld-linux-x86-64.so.2'

# Libraries the HIP runtime opens with dlopen at run time (seen in the process
# of a GPU training run), in addition to its DT_NEEDED closure.
DLOPENED_LIBS = [
    'libhsa-amd-aqlprofile64.so.1',
]

# The ROCm components whose libraries the archive carries; their share/doc/<component>
# directories hold the license files, and share/doc/NOTICES.txt covers the third-party
# code in the SDK.
ROCM_LICENSE_COMPONENTS = ['hip', 'rocr', 'amd_comgr', 'hsa-amd-aqlprofile', 'rocprofiler-register', 'rocm-core']

# Windows: the DLL the HIP runtime loads at run time in addition to its imports,
# and the component whose license covers each bundled DLL.
WINDOWS_RUNTIME_LOADED_DLLS = ['amd_comgr.dll']
WINDOWS_LICENSE_COMPONENTS = {'amdhip64': 'hip', 'amd_comgr': 'amd_comgr', 'rocm_kpack': 'rocm_kpack'}
# The DLLs of the Visual C++ 2015-2022 Redistributable (x64) that the archive's
# documentation names as a prerequisite instead of bundling them.
VC_REDIST_DLLS = ('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')
VC_REDIST_URL = 'https://aka.ms/vs/17/release/vc_redist.x64.exe'


def run(cmd, **kwargs):
    print('+ ' + ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def python_info(python):
    code = (
        'import sys, sysconfig, numpy; '
        'print(sys.base_prefix); print(numpy.get_include()); '
        'print("%d.%d" % sys.version_info[:2]); print(sysconfig.get_paths()["scripts"])'
    )
    out = subprocess.run([python, '-c', code], check=True, stdout=subprocess.PIPE, text=True).stdout.split('\n')
    return {'root': out[0], 'numpy_include': out[1], 'version': out[2], 'scripts': out[3]}


def cmake_python_args(python):
    info = python_info(python)
    return [
        '-UPython3_*',
        '-UCYTHON_*',
        f'-DPython3_ROOT_DIR={info["root"]}',
        f'-DPython3_EXECUTABLE={python}',
        f'-DPython3_NumPy_INCLUDE_DIR={info["numpy_include"]}',
        f'-DCython_ROOT={info["scripts"]}',
    ]


def rocm_targets(rocm_root):
    with open(os.path.join(rocm_root, 'share', 'therock', 'dist_info.json')) as f:
        return json.load(f)['dist_amdgpu_targets']


def rocm_version(build_dir):
    marker = os.path.join(build_dir, ROCM_BUILD_MARKER)
    if not os.path.exists(marker):
        raise RuntimeError(f'{marker} does not exist: {build_dir} is not configured with -DHAVE_HIP=ON')
    with open(marker) as f:
        return '.'.join(f.read().strip().split('.')[:2])


def catboost_version():
    d = {}
    with open(os.path.join(PYTHON_PACKAGE_DIR, 'catboost', 'version.py')) as f:
        exec(f.read(), d)
    return d['VERSION']


def rocm_revision():
    d = {}
    with open(os.path.join(PYTHON_PACKAGE_DIR, 'catboost', '_rocm_revision.py')) as f:
        exec(f.read(), d)
    return d['REVISION']


def release_version(build_dir):
    return f'{catboost_version()}+rocm{rocm_version(build_dir)}.amd{rocm_revision()}'


def configure_windows(args):
    clang_cl = os.path.join(args.rocm_root, 'lib', 'llvm', 'bin', 'clang-cl.exe')
    targets = rocm_targets(args.rocm_root)
    cmd = [
        'cmake', '-G', 'Ninja', '-S', SRC_ROOT, '-B', args.build_dir,
        '-DCMAKE_BUILD_TYPE=Release',
        '-DHAVE_HIP=ON',
        f'-DROCM_PATH={args.rocm_root}',
        f'-DCMAKE_PREFIX_PATH={args.rocm_root}',
        f'-DCMAKE_C_COMPILER={clang_cl}',
        f'-DCMAKE_CXX_COMPILER={clang_cl}',
        f'-DCMAKE_HIP_COMPILER={clang_cl}',
        f'-DCMAKE_HIP_ARCHITECTURES={targets}',
        f'-DGPU_TARGETS={targets}',
        '-DCMAKE_HIP_FLAGS=--offload-compress --offload-jobs=1',
        '-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
        '-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=' + os.path.join(SRC_ROOT, 'cmake', 'conan_provider.cmake'),
    ] + cmake_python_args(args.python)
    run(cmd, env=dict(os.environ, CC=clang_cl, CXX=clang_cl))
    print(f'ROCm {rocm_version(args.build_dir)}, release version {release_version(args.build_dir)}')


def configure(args):
    if IS_WINDOWS:
        return configure_windows(args)
    clang = os.path.join(args.rocm_root, 'lib', 'llvm', 'bin', 'clang')
    targets = rocm_targets(args.rocm_root)
    cmd = [
        'cmake', '-G', 'Ninja', '-S', SRC_ROOT, '-B', args.build_dir,
        '-DCMAKE_BUILD_TYPE=Release',
        '-DHAVE_HIP=ON',
        f'-DROCM_PATH={args.rocm_root}',
        f'-DCMAKE_PREFIX_PATH={args.rocm_root}',
        f'-DCMAKE_C_COMPILER={clang}',
        f'-DCMAKE_CXX_COMPILER={clang}++',
        f'-DCMAKE_HIP_COMPILER={clang}++',
        f'-DCMAKE_HIP_ARCHITECTURES={targets}',
        f'-DGPU_TARGETS={targets}',
        '-DCMAKE_HIP_FLAGS=--offload-compress --offload-jobs=1',
        '-DCMAKE_C_STANDARD_LIBRARIES=-lc -lm',
        '-DCMAKE_CXX_STANDARD_LIBRARIES=-lc -lm',
        '-DCMAKE_HIP_STANDARD_LIBRARIES=-lc -lm',
        '-DCMAKE_POSITION_INDEPENDENT_CODE=On',
        '-DCMAKE_SKIP_BUILD_RPATH=ON',
        '-DCB_HIP_EXECUTABLE_RPATH=$ORIGIN/lib',
        '-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=' + os.path.join(SRC_ROOT, 'cmake', 'conan_provider.cmake'),
    ] + cmake_python_args(args.python)
    run(cmd, env=dict(os.environ, CC=clang, CXX=clang + '++'))
    print(f'ROCm {rocm_version(args.build_dir)}, release version {release_version(args.build_dir)}')


def ninja(build_dir, targets, jobs):
    run(['ninja', '-C', build_dir] + ([f'-j{jobs}'] if jobs else []) + targets)


def wheels(args):
    os.makedirs(args.out_dir, exist_ok=True)
    for python in args.python:
        run(['cmake', args.build_dir] + cmake_python_args(python))
        ninja(args.build_dir, ['_catboost', '_hnsw'], args.jobs)
        dist_dir = tempfile.mkdtemp(prefix='dist-', dir=args.out_dir)
        shutil.rmtree(os.path.join(PYTHON_PACKAGE_DIR, '.eggs'), ignore_errors=True)
        run(
            [
                python, 'setup.py', 'bdist_wheel', '--dist-dir', dist_dir,
                '--plat-name', args.plat_name, '--with-hnsw', '--prebuilt-widget',
                f'--prebuilt-extensions-build-root-dir={os.path.abspath(args.build_dir)}',
            ],
            cwd=PYTHON_PACKAGE_DIR,
        )
        for name in os.listdir(dist_dir):
            os.replace(os.path.join(dist_dir, name), os.path.join(args.out_dir, name))
            print(f'wheel: {os.path.join(args.out_dir, name)}')
        os.rmdir(dist_dir)


def elf_needed(path):
    from elftools.elf.dynamic import DynamicSection
    from elftools.elf.elffile import ELFFile
    with open(path, 'rb') as f:
        elf = ELFFile(f)
        needed = []
        for section in elf.iter_sections():
            if isinstance(section, DynamicSection):
                needed += [t.needed for t in section.iter_tags() if t.entry.d_tag == 'DT_NEEDED']
        return needed


def manylinux_policy(plat_name):
    import auditwheel.policy
    policy_name, arch = re.fullmatch(r'(manylinux_\d+_\d+)_(\w+)', plat_name).groups()
    with open(os.path.join(os.path.dirname(auditwheel.policy.__file__), 'manylinux-policy.json')) as f:
        for policy in json.load(f):
            if policy['name'] == policy_name:
                return policy, arch
    raise RuntimeError(f'auditwheel knows no policy {policy_name}')


def runtime_closure(exe, rocm_root, system_libs):
    """The HIP runtime libraries the executable needs, as paths relative to <rocm>/lib."""
    lib_dir = os.path.join(rocm_root, 'lib')
    search = [lib_dir, os.path.join(lib_dir, 'rocm_sysdeps', 'lib'), os.path.join(lib_dir, 'llvm', 'lib')]
    found, pending = {}, list(elf_needed(exe)) + DLOPENED_LIBS
    while pending:
        name = pending.pop()
        if name in found or name in system_libs:
            continue
        for d in search:
            if os.path.exists(os.path.join(d, name)):
                found[name] = os.path.relpath(os.path.join(d, name), lib_dir)
                pending += elf_needed(os.path.join(d, name))
                break
        else:
            raise RuntimeError(f'{name} (needed by {exe} or its libraries) is neither a system library nor in {search}')
    return sorted(found.values())


def pe_imports(rocm_root, path):
    readobj = os.path.join(rocm_root, 'lib', 'llvm', 'bin', 'llvm-readobj.exe')
    out = subprocess.run([readobj, '--coff-imports', path], check=True, stdout=subprocess.PIPE, text=True).stdout
    return sorted(set(re.findall(r'^\s*Name: (\S+)$', out, re.MULTILINE)))


def is_vc_runtime_dll(name):
    """A DLL of the Visual C++ Redistributable, which a clean Windows installation does not have."""
    return re.fullmatch(r'(vcruntime|msvcp|concrt|vccorlib|vcomp|vcamp|mfc)\d+.*\.dll', name.lower()) is not None


def is_windows_system_dll(name):
    # The Visual C++ runtime and the GPU runtime are found in System32 only where the
    # redistributable or the display driver installed them.
    if is_vc_runtime_dll(name) or name.lower().startswith(('amdhip64', 'amd_comgr', 'hiprtc', 'rocm_')):
        return False
    if name.lower().startswith(('api-ms-', 'ext-ms-')):
        return True
    return os.path.exists(os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', name))


def windows_runtime_closure(exe, rocm_root):
    """The ROCm DLLs the executable needs, as paths in <rocm>/bin, and the Visual C++ runtime DLLs they import."""
    bin_dir = os.path.join(rocm_root, 'bin')
    found, vc_runtime, pending = {}, set(), pe_imports(rocm_root, exe) + WINDOWS_RUNTIME_LOADED_DLLS
    while pending:
        name = pending.pop()
        if name.lower() in found:
            continue
        # The SDK comes first: the display driver may install its own copy of a HIP DLL in System32.
        path = os.path.join(bin_dir, name)
        if os.path.exists(path):
            found[name.lower()] = path
            pending += pe_imports(rocm_root, path)
        elif is_vc_runtime_dll(name):
            vc_runtime.add(name)
        elif not is_windows_system_dll(name):
            raise RuntimeError(f'{name} (needed by {exe} or its DLLs) is neither a system DLL nor in {bin_dir}')
    return sorted(found.values()), sorted(vc_runtime, key=str.lower)


def windows_license_folder(rocm_root, component, extra_licenses):
    candidates = [os.path.join(rocm_root, 'share', 'doc', component)]
    if extra_licenses:
        candidates.append(os.path.join(extra_licenses, component))
    for d in candidates:
        if os.path.isdir(d):
            return d
    raise RuntimeError(f'no license folder for {component}: neither the ROCm SDK nor --extra-licenses has one')


def cli_windows(args):
    ninja(args.build_dir, [CLI_TARGET.replace(os.sep, '/')], args.jobs)
    name = f'catboost-{release_version(args.build_dir)}-windows-x86_64'
    stage = tempfile.mkdtemp(prefix='cli-', dir=args.out_dir)
    top = os.path.join(stage, name)
    os.makedirs(top)
    shutil.copy2(os.path.join(args.build_dir, CLI_TARGET), top)
    components = set()
    dlls, vc_runtime = windows_runtime_closure(os.path.join(top, 'catboost.exe'), args.rocm_root)
    if vc_runtime:
        print(f'not bundled: the Visual C++ runtime ({", ".join(vc_runtime)})')
        undocumented = [n for n in vc_runtime if n.lower() not in VC_REDIST_DLLS]
        if undocumented:
            print(f'warning: not covered by the documented Visual C++ 2015-2022 Redistributable prerequisite: {", ".join(undocumented)}')
        else:
            print(f'note: the archive needs the Microsoft Visual C++ 2015-2022 Redistributable (x64), {VC_REDIST_URL}; '
                  'check it with --allow-vc-redist')
    for path in dlls:
        shutil.copy2(path, top)
        print(f'bundled: {os.path.basename(path)}')
        for prefix, component in WINDOWS_LICENSE_COMPONENTS.items():
            if os.path.basename(path).lower().startswith(prefix):
                components.add(component)
                break
        else:
            raise RuntimeError(f'no license component is known for {path}')
    licenses = os.path.join(top, 'licenses')
    os.makedirs(licenses)
    shutil.copy2(os.path.join(SRC_ROOT, 'LICENSE'), top)
    notices = os.path.join(args.rocm_root, 'share', 'doc', 'NOTICES.txt')
    if not os.path.exists(notices) and args.extra_licenses:
        notices = os.path.join(args.extra_licenses, 'NOTICES.txt')
    if not os.path.exists(notices):
        raise RuntimeError('no NOTICES.txt: neither the ROCm SDK nor --extra-licenses has one')
    shutil.copy2(notices, licenses)
    print(f'licenses: NOTICES.txt from {notices}')
    for component in sorted(components):
        src = windows_license_folder(args.rocm_root, component, args.extra_licenses)
        shutil.copytree(src, os.path.join(licenses, component))
        print(f'licenses: {component} from {src}')
    archive = shutil.make_archive(os.path.join(args.out_dir, name), 'zip', stage, name)
    shutil.rmtree(stage)
    print(f'archive: {archive}')


def cli(args):
    if IS_WINDOWS:
        return cli_windows(args)
    if not sys.platform.startswith('linux'):
        raise RuntimeError('the executable archive is built on Linux and Windows only')
    ninja(args.build_dir, [CLI_TARGET], args.jobs)
    policy, _ = manylinux_policy(args.plat_name)
    name = f'catboost-{release_version(args.build_dir)}-linux-x86_64'
    stage = tempfile.mkdtemp(prefix='cli-', dir=args.out_dir)
    top = os.path.join(stage, name)
    os.makedirs(os.path.join(top, 'lib'))
    shutil.copy2(os.path.join(args.build_dir, CLI_TARGET), top)
    for rel in runtime_closure(os.path.join(top, 'catboost'), args.rocm_root, set(policy['lib_whitelist']) | {LOADER}):
        dst = os.path.join(top, 'lib', rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.realpath(os.path.join(args.rocm_root, 'lib', rel)), dst)
        print(f'bundled: lib/{rel}')
    licenses = os.path.join(top, 'licenses')
    os.makedirs(licenses)
    shutil.copy2(os.path.join(SRC_ROOT, 'LICENSE'), top)
    doc_dir = os.path.join(args.rocm_root, 'share', 'doc')
    shutil.copy2(os.path.join(doc_dir, 'NOTICES.txt'), licenses)
    for component in ROCM_LICENSE_COMPONENTS:
        shutil.copytree(os.path.join(doc_dir, component), os.path.join(licenses, component))
    if args.extra_licenses:
        sdk_doc_dirs = [doc_dir, os.path.join(args.rocm_root, 'lib', 'rocm_sysdeps', 'share', 'doc')]
        for component in sorted(os.listdir(args.extra_licenses)):
            src = os.path.join(args.extra_licenses, component)
            dst = os.path.join(licenses, component)
            if not os.path.isdir(src) or os.path.exists(dst):
                continue
            for sdk_doc_dir in sdk_doc_dirs:
                if os.path.isdir(os.path.join(sdk_doc_dir, component)):
                    src = os.path.join(sdk_doc_dir, component)
                    break
            shutil.copytree(src, dst)
            print(f'licenses: {component} from {src}')
    archive = os.path.join(args.out_dir, name + '.tar.gz')
    with tarfile.open(archive, 'w:gz') as tar:
        tar.add(top, arcname=name)
    shutil.rmtree(stage)
    print(f'archive: {archive}')


def elf_report(path):
    """(versioned symbol references, RUNPATH/RPATH entries, DT_NEEDED) of an ELF file."""
    from elftools.elf.dynamic import DynamicSection
    from elftools.elf.elffile import ELFFile
    from elftools.elf.gnuversions import GNUVerNeedSection
    with open(path, 'rb') as f:
        elf = ELFFile(f)
        versions, rpaths, needed = set(), [], []
        for section in elf.iter_sections():
            if isinstance(section, GNUVerNeedSection):
                for _, auxiliaries in section.iter_versions():
                    versions.update(a.name for a in auxiliaries)
            elif isinstance(section, DynamicSection):
                for tag in section.iter_tags():
                    if tag.entry.d_tag == 'DT_RUNPATH':
                        rpaths += tag.runpath.split(':')
                    elif tag.entry.d_tag == 'DT_RPATH':
                        rpaths += tag.rpath.split(':')
                    elif tag.entry.d_tag == 'DT_NEEDED':
                        needed.append(tag.needed)
        return versions, rpaths, needed


def is_elf(data):
    return data[:4] == b'\x7fELF'


def check_elf(label, path, policy, arch, allowed_rpaths, allowed_needed):
    symbol_versions = policy['symbol_versions'][arch]
    versions, rpaths, needed = elf_report(path)
    errors = []
    for v in sorted(versions):
        prefix, _, number = v.partition('_')
        if prefix in symbol_versions and number not in symbol_versions[prefix]:
            errors.append(f'{label}: needs {v}, not in {policy["name"]}')
    for r in rpaths:
        if r not in allowed_rpaths:
            errors.append(f'{label}: RUNPATH/RPATH entry {r!r}')
    for n in needed:
        if n not in policy['lib_whitelist'] and n != LOADER and n not in allowed_needed:
            errors.append(f'{label}: needs {n}, neither in the {policy["name"]} whitelist nor shipped')
    return errors


def check_windows(args):
    if not args.rocm_root:
        raise RuntimeError('check needs --rocm-root on Windows (for llvm-readobj)')
    errors = []
    for artifact in args.artifacts:
        with open(artifact, 'rb') as f:
            sha256 = hashlib.sha256(f.read()).hexdigest()
        print(f'{sha256}  {artifact}')
        base = os.path.basename(artifact)
        is_wheel = base.endswith('.whl')
        if is_wheel and not base.endswith(f'-{args.plat_name}.whl'):
            errors.append(f'{base}: platform tag is not {args.plat_name}')
        if not is_wheel and not base.endswith('.zip'):
            raise RuntimeError(f'{artifact}: not a wheel or a .zip archive')
        with tempfile.TemporaryDirectory() as tmp:
            shutil.unpack_archive(artifact, tmp, 'zip')
            binaries = []
            for root, _, files in os.walk(tmp):
                binaries += [os.path.join(root, n) for n in files if n.lower().endswith(('.exe', '.dll', '.pyd'))]
            if not binaries:
                errors.append(f'{base}: no executables or DLLs')
            for path in binaries:
                label = f'{base}:{os.path.relpath(path, tmp)}'
                name = os.path.basename(path).lower()
                if is_wheel and name.startswith(('amdhip64', 'amd_comgr')):
                    errors.append(f'{label}: the HIP runtime must come from the ROCm Python packages')
                beside = {n.lower() for n in os.listdir(os.path.dirname(path))}
                for imp in pe_imports(args.rocm_root, path):
                    low = imp.lower()
                    if is_wheel and (low.startswith('amdhip64') or re.fullmatch(r'python3\d*\.dll', low)):
                        continue
                    # python.org CPython ships these two next to python.exe.
                    if is_wheel and low in ('vcruntime140.dll', 'vcruntime140_1.dll'):
                        continue
                    if not is_wheel and low in beside:
                        continue
                    if not is_wheel and args.allow_vc_redist and low in VC_REDIST_DLLS:
                        continue
                    if is_vc_runtime_dll(imp):
                        errors.append(f'{label}: needs {imp} of the Visual C++ Redistributable, not shipped')
                    elif not is_windows_system_dll(imp):
                        errors.append(f'{label}: needs {imp}, neither a system DLL nor shipped')
    for e in errors:
        print('FAIL ' + e)
    if errors:
        sys.exit(1)
    print(f'OK: {len(args.artifacts)} artifacts meet {args.plat_name}')


def check(args):
    if IS_WINDOWS:
        return check_windows(args)
    policy, arch = manylinux_policy(args.plat_name)
    errors = []
    for artifact in args.artifacts:
        with open(artifact, 'rb') as f:
            sha256 = hashlib.sha256(f.read()).hexdigest()
        print(f'{sha256}  {artifact}')
        base = os.path.basename(artifact)
        with tempfile.TemporaryDirectory() as tmp:
            if base.endswith('.whl'):
                if not base.endswith(f'-{args.plat_name}.whl'):
                    errors.append(f'{base}: platform tag is not {args.plat_name}')
                shutil.unpack_archive(artifact, tmp, 'zip')
                allowed_rpaths, allowed_needed = set(), {'libamdhip64.so.7'}
            elif base.endswith('.tar.gz'):
                with tarfile.open(artifact) as tar:
                    tar.extractall(tmp)
                allowed_rpaths = None
                allowed_needed = set()
                for root, _, files in os.walk(tmp):
                    allowed_needed.update(files)
            else:
                raise RuntimeError(f'{artifact}: not a wheel or a .tar.gz archive')
            elf_files = []
            for root, _, files in os.walk(tmp):
                for name in files:
                    path = os.path.join(root, name)
                    if os.path.islink(path):
                        continue
                    with open(path, 'rb') as f:
                        if is_elf(f.read(4)):
                            elf_files.append(path)
            for path in elf_files:
                rel = os.path.relpath(path, tmp)
                label = f'{base}:{rel}'
                if base.endswith('.whl'):
                    if os.path.basename(path).startswith('libamdhip64'):
                        errors.append(f'{label}: the HIP runtime must come from the ROCm Python packages')
                    rpaths = allowed_rpaths
                elif rel.count(os.sep) == 1:
                    # the executable at the top of the archive finds the libraries in lib/
                    rpaths = {'$ORIGIN/lib'}
                else:
                    # the bundled ROCm libraries resolve each other through $ORIGIN-relative entries
                    rpaths = {r for r in elf_report(path)[1] if r.startswith('$ORIGIN')}
                errors += check_elf(label, path, policy, arch, rpaths, allowed_needed)
            if not elf_files:
                errors.append(f'{base}: no ELF files')
    for e in errors:
        print('FAIL ' + e)
    if errors:
        sys.exit(1)
    print(f'OK: {len(args.artifacts)} artifacts meet {args.plat_name}')


def write_synthetic_data(work_dir):
    import random
    rng = random.Random(42)
    for name, rows in (('train.tsv', 4000), ('test.tsv', 1000)):
        with open(os.path.join(work_dir, name), 'w') as f:
            for _ in range(rows):
                x = [rng.gauss(0, 1) for _ in range(10)]
                logit = 1.5 * x[0] - 2.0 * x[1] + x[2] * x[3] + 0.5 * rng.gauss(0, 1)
                f.write('\t'.join([str(int(logit > 0))] + ['%.6f' % v for v in x]) + '\n')
    with open(os.path.join(work_dir, 'pool.cd'), 'w') as f:
        f.write('0\tLabel\n')


def fit(exe, data_dir, out_dir, env, gpu_ram_part=None):
    cmd = [
        exe, 'fit', '--task-type', 'GPU', '--devices', '0',
        '-f', os.path.join(data_dir, 'train.tsv'), '-t', os.path.join(data_dir, 'test.tsv'),
        '--cd', os.path.join(data_dir, 'pool.cd'), '--loss-function', 'Logloss',
        '-i', '200', '--depth', '6', '--random-seed', '42', '--use-best-model', 'false', '--train-dir', out_dir,
    ]
    if gpu_ram_part is not None:
        cmd += ['--gpu-ram-part', str(gpu_ram_part)]
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        sys.stdout.write(p.stdout[-4000:])
        sys.stdout.write(p.stderr[-4000:])
        raise RuntimeError(f'{exe} fit exited with {p.returncode}')
    with open(os.path.join(out_dir, 'test_error.tsv')) as f:
        test_error = f.read()
    best = re.findall(r'bestTest = ([0-9.e+-]+)', p.stdout)
    loaded = re.findall(r'calling init: (\S+)', p.stderr)
    return test_error, best[-1] if best else None, loaded


def windows_process_modules(pid):
    """Paths of the modules loaded in a running process (empty when it cannot be read, e.g. it has exited)."""
    import ctypes
    from ctypes import wintypes
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.EnumProcessModulesEx.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.DWORD,
    ]
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    process_query_information, process_vm_read, list_modules_all = 0x0400, 0x0010, 0x03
    handle = kernel32.OpenProcess(process_query_information | process_vm_read, False, pid)
    if not handle:
        return []
    try:
        modules = (wintypes.HMODULE * 4096)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(handle, modules, ctypes.sizeof(modules), ctypes.byref(needed), list_modules_all):
            return []
        count = min(needed.value // ctypes.sizeof(wintypes.HMODULE), len(modules))
        buf = ctypes.create_unicode_buffer(32768)
        paths = []
        for module in modules[:count]:
            if module and psapi.GetModuleFileNameExW(handle, module, buf, len(buf)):
                paths.append(buf.value)
        return paths
    finally:
        kernel32.CloseHandle(handle)


def fit_windows(exe, data_dir, out_dir, env, gpu_ram_part=None):
    """fit(), also returning every module seen loaded in the process while it ran."""
    import time
    cmd = [
        exe, 'fit', '--task-type', 'GPU', '--devices', '0',
        '-f', os.path.join(data_dir, 'train.tsv'), '-t', os.path.join(data_dir, 'test.tsv'),
        '--cd', os.path.join(data_dir, 'pool.cd'), '--loss-function', 'Logloss',
        '-i', '200', '--depth', '6', '--random-seed', '42', '--use-best-model', 'false', '--train-dir', out_dir,
    ]
    if gpu_ram_part is not None:
        cmd += ['--gpu-ram-part', str(gpu_ram_part)]
    loaded = set()
    with tempfile.TemporaryFile('w+') as out, tempfile.TemporaryFile('w+') as err:
        p = subprocess.Popen(cmd, env=env, stdout=out, stderr=err, text=True)
        while p.poll() is None:
            loaded.update(windows_process_modules(p.pid))
            time.sleep(0.05)
        out.seek(0)
        stdout = out.read()
        err.seek(0)
        stderr = err.read()
    loaded = sorted(loaded, key=str.lower)
    if p.returncode != 0:
        sys.stdout.write(stdout[-4000:])
        sys.stdout.write(stderr[-4000:])
        for path in loaded:
            print(f'  loaded {path}')
        raise RuntimeError(f'{exe} fit exited with {p.returncode}')
    with open(os.path.join(out_dir, 'test_error.tsv')) as f:
        test_error = f.read()
    best = re.findall(r'bestTest = ([0-9.e+-]+)', stdout)
    return test_error, best[-1] if best else None, loaded


def smoke_windows(args):
    """GPU training with the executable from the archive, in an environment that names no ROCm installation."""
    work = os.path.abspath(args.work_dir)
    os.makedirs(work, exist_ok=True)
    shutil.unpack_archive(args.archive, work, 'zip')
    top = os.path.join(work, os.path.basename(args.archive)[:-len('.zip')])
    data_dir = args.data_dir
    if data_dir is None:
        data_dir = work
        write_synthetic_data(data_dir)
    system_root = os.environ.get('SystemRoot', r'C:\Windows')
    drop = ('PATH', 'ROCM_PATH', 'ROCM_HOME', 'HIP_PATH', 'HIP_DEVICE_LIB_PATH')
    env = {k: v for k, v in os.environ.items() if k.upper() not in drop}
    env['PATH'] = os.path.join(system_root, 'System32') + ';' + system_root
    # The bundled DLLs must be the ones loaded, not a copy the display driver installed in System32.
    bundled = {n.lower() for n in os.listdir(top) if n.lower().endswith('.dll')}
    top_dir = os.path.normcase(os.path.realpath(top))
    errors, results = [], []
    for i in range(2):
        out = os.path.join(work, f'run{i}')
        os.makedirs(out, exist_ok=True)
        test_error, best, loaded = fit_windows(os.path.join(top, 'catboost.exe'), data_dir, out, env, args.gpu_ram_part)
        results.append(test_error)
        print(f'run {i}: bestTest {best}')
        seen = set()
        for path in loaded:
            name = os.path.basename(path).lower()
            inside = os.path.dirname(os.path.normcase(os.path.realpath(path))) == top_dir
            print(f'  loaded {"archive" if inside else "system "} {path}')
            if inside:
                seen.add(name)
            elif name in bundled or name.startswith(('amdhip64', 'amd_comgr', 'hiprtc', 'rocm_')):
                errors.append(f'run {i}: {path} was loaded from outside the archive')
        for name in sorted(bundled - seen):
            errors.append(f'run {i}: the bundled {name} was not seen loading')
    if results[0] != results[1]:
        errors.append('the two GPU runs differ in test_error.tsv')
    if args.reference_test_error:
        with open(args.reference_test_error) as f:
            if f.read() != results[0]:
                errors.append(f'test_error.tsv differs from {args.reference_test_error}')
            else:
                print(f'test_error.tsv is identical to {args.reference_test_error}')
    for e in errors:
        print('FAIL ' + e)
    if errors:
        sys.exit(1)
    print('OK')


def smoke(args):
    """GPU training with the executable from the archive, in an environment that names no ROCm installation."""
    if IS_WINDOWS:
        return smoke_windows(args)
    work = os.path.abspath(args.work_dir)
    os.makedirs(work, exist_ok=True)
    with tarfile.open(args.archive) as tar:
        tar.extractall(work)
        top = os.path.join(work, tar.getnames()[0].split('/')[0])
    data_dir = args.data_dir
    if data_dir is None:
        data_dir = work
        write_synthetic_data(data_dir)
    env = {k: v for k, v in os.environ.items() if k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD', 'ROCM_PATH', 'HIP_PATH')}
    env['PATH'] = '/usr/bin:/bin'
    env['LD_DEBUG'] = 'libs'
    errors, results = [], []
    for i in range(2):
        out = os.path.join(work, f'run{i}')
        os.makedirs(out, exist_ok=True)
        test_error, best, loaded = fit(os.path.join(top, 'catboost'), data_dir, out, env, args.gpu_ram_part)
        results.append(test_error)
        print(f'run {i}: bestTest {best}')
        for path in sorted(set(loaded)):
            inside = os.path.realpath(path).startswith(os.path.realpath(top) + os.sep)
            print(f'  loaded {"archive" if inside else "system "} {path}')
            if not inside and not os.path.basename(path).startswith(('libc.', 'libm.', 'libdl.', 'librt.', 'libpthread.', 'libstdc++.', 'libgcc_s.', 'ld-linux')):
                errors.append(f'{path} was loaded from outside the archive')
        if not any(os.path.basename(p).startswith('libamdhip64') for p in loaded):
            errors.append('libamdhip64 was not seen loading')
    if results[0] != results[1]:
        errors.append('the two GPU runs differ in test_error.tsv')
    if args.reference_test_error:
        with open(args.reference_test_error) as f:
            if f.read() != results[0]:
                errors.append(f'test_error.tsv differs from {args.reference_test_error}')
            else:
                print(f'test_error.tsv is identical to {args.reference_test_error}')
    for e in errors:
        print('FAIL ' + e)
    if errors:
        sys.exit(1)
    print('OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('configure')
    p.add_argument('--rocm-root', required=True)
    p.add_argument('--build-dir', required=True)
    p.add_argument('--python', required=True)
    p.set_defaults(func=configure)

    p = sub.add_parser('wheels')
    p.add_argument('--build-dir', required=True)
    p.add_argument('--python', required=True, action='append')
    p.add_argument('--out-dir', required=True)
    p.add_argument('--plat-name', default=DEFAULT_PLAT_NAME)
    p.add_argument('--jobs', type=int)
    p.set_defaults(func=wheels)

    p = sub.add_parser('cli')
    p.add_argument('--rocm-root', required=True)
    p.add_argument('--build-dir', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--plat-name', default=DEFAULT_PLAT_NAME)
    p.add_argument('--jobs', type=int)
    p.add_argument('--extra-licenses', help='directory of license folders for bundled libraries the ROCm SDK ships no license for')
    p.set_defaults(func=cli)

    p = sub.add_parser('check')
    p.add_argument('--plat-name', default=DEFAULT_PLAT_NAME)
    p.add_argument('--rocm-root', help='the ROCm SDK whose llvm-readobj lists the DLL imports (Windows only)')
    p.add_argument('--allow-vc-redist', action='store_true',
                   help='accept the Visual C++ 2015-2022 Redistributable DLLs (' + ', '.join(VC_REDIST_DLLS) +
                   ') as an unbundled prerequisite of a .zip archive (Windows only)')
    p.add_argument('artifacts', nargs='+')
    p.set_defaults(func=check)

    p = sub.add_parser('smoke')
    p.add_argument('--archive', required=True)
    p.add_argument('--work-dir', required=True)
    p.add_argument('--data-dir', help='train.tsv, test.tsv and pool.cd; generated when not given')
    p.add_argument('--reference-test-error', help='test_error.tsv of a reference run on the same data')
    p.add_argument('--gpu-ram-part', type=float, help='passed to catboost fit; by default it reserves 95%% of the free GPU memory')
    p.set_defaults(func=smoke)

    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
