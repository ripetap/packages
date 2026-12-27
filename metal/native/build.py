#!/usr/bin/env python3
"""Build optional Metal slices plus SDK-independent unavailable stubs."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
DEFAULTS = ['macos-arm64','macos-x64','linux-arm64','linux-x64','windows-arm64','windows-x64']
TRIPLES = {'macos-arm64':'arm64-apple-macos11','macos-x64':'x86_64-apple-macos11',
           'linux-arm64':'aarch64-linux-gnu','linux-x64':'x86_64-linux-gnu',
           'windows-arm64':'aarch64-pc-windows-msvc','windows-x64':'x86_64-pc-windows-msvc',
           'linux-riscv64':'riscv64-linux-gnu','linux-loongarch64':'loongarch64-linux-gnu'}


REQUIRED_CUDA_KERNELS = [
    'xu_gemv_f16_nt', 'xu_gemv_f32_nt',
    'xu_gemm_f16_nt', 'xu_gemm_f16_nt_sm', 'xu_gemm_f16_nn', 'xu_gemm_f32_nt', 'xu_gemm_f32_nn', 'xu_gemm_f32_tn',
    'xu_f16_to_f32', 'xu_f32_to_f16',
    'xu_add_f32', 'xu_add_row_bias_f32', 'xu_mul_f32', 'xu_swiglu_f32', 'xu_geglu_f32',
    'xu_gelu_f32', 'xu_silu_f32', 'xu_scale_f32', 'xu_leaky_relu_f32', 'xu_tanh_f32',
    'xu_rmsnorm_f32', 'xu_add_rmsnorm_f32', 'xu_layernorm_f32', 'xu_qk_norm_f32',
    'xu_adaln_f32', 'xu_softmax_f32', 'xu_argmax_f32',
    'xu_rope_f32', 'xu_rope_freqs_f32', 'xu_rope_yarn_f32',
    'xu_kv_append_f16', 'xu_kv_append_f32', 'xu_attention_f16', 'xu_attention_f32',
    'xu_conv1d_f32', 'xu_conv_transpose1d_f32', 'xu_conv_transpose1d_fold_f32', 'xu_snake_f32', 'xu_embedding_f32',
    'xu_gemv_q4_0_f32', 'xu_gemv_q8_0_f32', 'xu_gemv_q4_k_f32', 'xu_gemv_q6_k_f32',
]


def find_llvm_clang():
    cands = []
    if os.environ.get('LLVM_CLANG'):
        cands.append(os.environ['LLVM_CLANG'])
    cands += ['/opt/homebrew/opt/llvm/bin/clang', '/usr/local/opt/llvm/bin/clang']
    which_clang = shutil.which('clang')
    if which_clang:
        cands.append(which_clang)
    for c in cands:
        if c and Path(c).is_file():
            try:
                res = subprocess.run([c, '--print-targets'], capture_output=True, text=True)
            except OSError:
                continue
            if res.returncode == 0 and 'nvptx64' in res.stdout:
                return c
    return None


def compile_cuda_ptx(work_dir: Path) -> Path:
    llvm_clang = find_llvm_clang()
    if not llvm_clang:
        raise SystemExit('Homebrew LLVM clang (with nvptx64 backend) is required to build CUDA PTX for xu_metal.dll')
    ptx_path = work_dir / 'cuda_kernels.ptx'
    cu_src = HERE / 'cuda_kernels.cu'
    cmd = [
        llvm_clang, '-x', 'cuda', '--cuda-device-only', '--cuda-gpu-arch=sm_61',
        '-Xclang', '-target-feature', '-Xclang', '+ptx64',
        '-nocudalib', '-nocudainc', '-O3', '-Wall', '-Werror', '-S',
        str(cu_src), '-o', str(ptx_path),
    ]
    subprocess.run(cmd, check=True)
    ptx = ptx_path.read_text(encoding='utf-8')
    if not re.search(r'^\s*\.version\s+\d+\.\d+\b', ptx, re.MULTILINE) or '.target sm_61' not in ptx or '.address_size 64' not in ptx:
        raise SystemExit('Generated PTX missing expected .version / .target sm_61 / .address_size 64 header')
    for bad in ('.extern .func', 'call.uni', '\n\tcall '):
        if bad in ptx:
            raise SystemExit(f'Generated PTX contains forbidden external/libdevice call: {bad!r}')
    missing = [k for k in REQUIRED_CUDA_KERNELS if f'.visible .entry {k}(' not in ptx]
    if missing:
        raise SystemExit(f'Generated PTX missing required kernels: {missing}')
    if ')XU_PTX"' in ptx:
        raise SystemExit('Generated PTX contains raw string terminator delimiter')
    inc_path = work_dir / 'cuda_kernels_ptx.inc'
    inc_path.write_text('static const char XU_CUDA_PTX[] = R"XU_PTX(\n' + ptx + '\n)XU_PTX";\n', encoding='utf-8')
    print(f'Compiled & verified CUDA PTX 6.4 (sm_61): {len(REQUIRED_CUDA_KERNELS)} kernels, {len(ptx)} bytes')
    return inc_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--target',action='append',choices=TRIPLES)
    parser.add_argument('--cc',help='clang executable; defaults to selected Xcode clang on macOS')
    parser.add_argument('--sdk',type=Path,help='matching macOS SDK for Metal slices')
    parser.add_argument('--xu-root',type=Path,default=Path(os.environ.get('XU_ROOT',HERE.parents[2]/'xu')))
    parser.add_argument('-o','--output',type=Path,default=HERE/'metal.xulib')
    parser.add_argument('--windows-dll',type=Path,help='build standalone Windows x64 CUDA+CPU compute xu_metal.dll using mingw-w64 + LLVM NVPTX')
    args = parser.parse_args()
    root = args.xu_root.expanduser().resolve()
    if args.windows_dll is not None:
        win_cxx = shutil.which('x86_64-w64-mingw32-g++')
        if not win_cxx: raise SystemExit('x86_64-w64-mingw32-g++ is required for --windows-dll')
        out_dll = args.windows_dll.expanduser().resolve()
        out_dll.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='xu-metal-win-') as temporary:
            work = Path(temporary)
            compile_cuda_ptx(work)
            cmd = [win_cxx, '-O3', '-std=c++17', '-mavx2', '-mfma', '-mf16c', '-DXM_ENABLE_CUDA=1', '-shared',
                   '-static', '-static-libgcc', '-static-libstdc++',
                   '-I' + str(work), '-I' + str(root / 'include'), '-I' + str(HERE),
                   str(HERE / 'cpu_backend.cpp'), '-o', str(out_dll)]
            subprocess.run(cmd, check=True)
        print(f'Built {out_dll}')
        return
    cc = args.cc
    if not cc:
        cc = subprocess.check_output(['xcrun','--find','clang'],text=True).strip() if sys.platform=='darwin' else shutil.which('clang')
    if not cc: raise SystemExit('clang is required')
    targets = args.target or DEFAULTS
    sdk = args.sdk
    if any(t.startswith('macos-') for t in targets) and sdk is None:
        compiler = Path(cc).resolve()
        developer = next((p for p in compiler.parents if p.name=='Developer'),None)
        candidate = developer/'Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk' if developer else None
        sdk = candidate if candidate and candidate.is_dir() else Path(subprocess.check_output(['xcrun','--sdk','macosx','--show-sdk-path'],text=True).strip())
    tool = [sys.executable,str(root/'scripts/xunative.py')]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='xu-metal-native-') as temporary:
        work = Path(temporary);slices=[]
        for target in targets:
            obj=work/(target+'.o');archive=work/(target+'.a')
            command=[cc,'--target='+TRIPLES[target],'-O2','-I'+str(root/'include'),'-I'+str(HERE),'-c']
            if target.startswith('macos-'):
                if not sdk or not sdk.is_dir(): raise SystemExit('matching macOS SDK is required')
                command+=['-fobjc-arc','-fmodules','-fmodules-cache-path='+str(work/'modules'),'-isysroot',str(sdk),str(HERE/'bridge.m')]
            else: command+=[str(HERE/'unavailable.c')]
            subprocess.run(command+['-o',str(obj)],check=True)
            subprocess.run(tool+['archive','--cc',cc,'--manifest',str(HERE/'native.json'),'--target',target,'--native',str(obj),'-o',str(archive)],check=True)
            slices+=['--slice',target+'='+str(archive)]
        out=work/'metal.xulib'
        subprocess.run(tool+['pack','--manifest',str(HERE/'native.json'),*slices,'-o',str(out)],check=True)
        # Publish only after every requested slice has built and validated.
        staged=args.output.with_name(args.output.name+'.tmp')
        shutil.copyfile(out,staged);staged.replace(args.output)
        # Also emit the dlopen dylib used by the Xu metal_native FFI package.
        if sys.platform == 'darwin' and any(t.startswith('macos-') for t in targets):
            dylib = HERE / 'libxu_metal.dylib'
            arch_flags = []
            if 'macos-arm64' in targets:
                arch_flags += ['-arch', 'arm64']
            if 'macos-x64' in targets:
                arch_flags += ['-arch', 'x86_64']
            link = [cc, *arch_flags, '-dynamiclib', '-fobjc-arc', '-fmodules',
                    '-fmodules-cache-path=' + str(work / 'modules-dylib'), '-O2',
                    '-I'+str(root/'include'), '-I'+str(HERE), '-isysroot', str(sdk),
                    '-framework', 'Metal', '-framework', 'MetalPerformanceShaders',
                    '-framework', 'Foundation',
                    '-install_name', '@rpath/libxu_metal.dylib',
                    '-o', str(dylib), str(HERE/'bridge.m')]
            subprocess.run(link, check=True)


if __name__=='__main__':main()
