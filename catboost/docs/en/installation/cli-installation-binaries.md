# Download

{% include [reusage-cli-releases-page](../_includes/work_src/reusage-cli/releases-page.md) %}

{% note info %}

{% include [reusage-installation-cli__gpu-support-from-the-box__p](../_includes/work_src/reusage-installation/cli__gpu-support-from-the-box__p.md) %}

{% include [installation-compute-capability-requirements](../_includes/work_src/reusage-code-examples/compute-capability-requirements.md) %}

{% include [installation-nvidia-driver-reqs](../_includes/work_src/reusage-code-examples/nvidia-driver-reqs.md) %}

{% endnote %}

{% note info %}

Executables with GPU support for AMD GPUs using [ROCm](https://www.amd.com/en/products/software/rocm.html) are published on the [{{ product }} ROCm releases page](https://github.com/AMD-Ecosystem/catboost/releases) as archives named after the ROCm release they are built for, for example `catboost-1.2.10+rocm10.2.amd0-linux-x86_64.tar.gz` or `catboost-1.2.10+rocm10.2.amd0-windows-x86_64.zip`. An archive contains the `catboost` executable together with the HIP runtime libraries it needs, so only the AMD GPU driver has to be installed. On Windows, the bundled HIP runtime libraries also need the [Microsoft Visual C++ 2015-2022 Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe), which the archive does not include. Extract it and run `catboost` from the extracted directory.

On AMD APUs (processors with an integrated GPU, such as the Radeon 8060S), the GPU memory that HIP reports includes shared system memory, so the default reservation of 95% of it can exceed what the system can back. Lower it with `--gpu-ram-part`, for example to a value from 0.1 to 0.3.

{% endnote %}
