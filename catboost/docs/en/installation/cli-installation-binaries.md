# Download

{% include [reusage-cli-releases-page](../_includes/work_src/reusage-cli/releases-page.md) %}

{% note info %}

{% include [reusage-installation-cli__gpu-support-from-the-box__p](../_includes/work_src/reusage-installation/cli__gpu-support-from-the-box__p.md) %}

{% include [installation-compute-capability-requirements](../_includes/work_src/reusage-code-examples/compute-capability-requirements.md) %}

{% include [installation-nvidia-driver-reqs](../_includes/work_src/reusage-code-examples/nvidia-driver-reqs.md) %}

{% endnote %}

{% note info %}

Executables with GPU support for AMD GPUs using [ROCm](https://www.amd.com/en/products/software/rocm.html) are published on the [{{ product }} ROCm releases page](https://github.com/AMD-Ecosystem/catboost/releases) as archives named after the ROCm release they are built for, for example `catboost-1.2.10+rocm10.2.amd0-linux-x86_64.tar.gz`. An archive contains the `catboost` executable together with the HIP runtime libraries it needs, so only the AMD GPU driver has to be installed. Extract it and run `catboost` from the extracted directory.

{% endnote %}
