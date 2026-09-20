#!/usr/bin/env bash
# Download individual DiffOps priors and datasets. Run with --help for names.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

readonly MICROSCOPY_DATA_URL='https://drive.google.com/drive/folders/1Kkpp78wpJXZYBQI37OEaHJp3pHoFIAab?usp=sharing'
readonly -a ALL_PRIORS=(ffhq256 inv_scatter mri_knee blackhole microscopy)
readonly -a ALL_DATASETS=(inv_scatter mri_knee blackhole microscopy)

usage() {
    cat <<'EOF'
Usage: ./download.sh [OPTIONS]

  --prior NAME       Download one prior (repeatable).
  --dataset NAME     Download one dataset (repeatable).
  --prior_all        Download every prior used by the DiffOps presets.
  --dataset_all      Download every available test dataset used by the presets.
  --kernelwizard     Download the auxiliary nonlinear-blur operator model.
  -h, --help         Show this help.

Prior names:   ffhq256, inv_scatter, mri_knee, blackhole, microscopy
Dataset names: inv_scatter, mri_knee, blackhole, microscopy

The microscopy dataset is a published Google Drive folder, so its selector
prints the link for manual download instead of attempting a partial folder
download. InverseBench does not publish the FFHQ PNG set in its data record.
EOF
}

die() {
    echo "Error: $*" >&2
    echo >&2
    usage >&2
    exit 2
}

download() {
    local url="$1"
    local output="$2"

    mkdir -p "$(dirname "$output")"
    if [[ -s "$output" ]]; then
        echo "Found $output"
        return
    fi

    echo "Downloading $output"
    curl -L --fail --retry 3 --output "${output}.part" "$url"
    mv "${output}.part" "$output"
}

download_gdrive() {
    local url="$1"
    local output="$2"

    mkdir -p "$(dirname "$output")"
    if [[ -s "$output" ]]; then
        echo "Found $output"
        return
    fi

    echo "Downloading $output"
    gdown --fuzzy "$url" -O "${output}.part"
    mv "${output}.part" "$output"
}

download_archive() {
    local url="$1"
    local archive="$2"

    download "$url" "$archive"
    echo "Extracting $archive into data/"
    unzip -q -n "$archive" -d data
}

download_prior() {
    case "$1" in
        ffhq256)
            # FFHQ-256 prior.
            download \
                https://github.com/devzhk/InverseBench/releases/download/diffusion-prior/ffhq256.pt \
                checkpoints/ffhq256.pt
            ;;
        inv_scatter)
            # Linear inverse-scattering prior.
            download \
                https://github.com/devzhk/InverseBench/releases/download/diffusion-prior/inv-scatter-5m.pt \
                checkpoints/inv-scatter-5m.pt
            ;;
        mri_knee)
            # Knee MRI prior.
            download \
                https://github.com/devzhk/InverseBench/releases/download/diffusion-prior/MRI-knee.pt \
                checkpoints/MRI-knee.pt
            ;;
        blackhole)
            # Black-hole imaging prior.
            download \
                https://github.com/devzhk/InverseBench/releases/download/diffusion-prior/blackhole-50k.pt \
                checkpoints/blackhole-50k.pt
            ;;
        microscopy)
            # UNet foundation prior for microscopy.
            download_gdrive \
                'https://drive.google.com/file/d/1Ux3-oHpUS5s-h9q5gFtQpcC0e6cl2CvP/view?usp=sharing' \
                checkpoints/microscopy.ckpt
            ;;
        *)
            die "unknown prior '$1'"
            ;;
    esac
}

download_dataset() {
    case "$1" in
        inv_scatter)
            # InverseBench linear inverse-scattering test set.
            download_archive \
                https://data.caltech.edu/api/records/zg89b-mpv16/files/inv-scatter-test.zip/content \
                data/inv-scatter-test.zip
            ;;
        mri_knee)
            # InverseBench fastMRI knee test set (about 2.4 GB compressed).
            download_archive \
                https://data.caltech.edu/api/records/zg89b-mpv16/files/knee_test_lmdb.zip/content \
                data/knee_test_lmdb.zip
            ;;
        blackhole)
            # InverseBench black-hole test/validation images and observation.
            download_archive \
                https://data.caltech.edu/api/records/zg89b-mpv16/files/blackhole.zip/content \
                data/blackhole.zip
            ;;
        microscopy)
            # Microscopy test dataset.
            echo "Microscopy test dataset (download manually into data/microscopy):"
            echo "$MICROSCOPY_DATA_URL"
            ;;
        *)
            die "unknown dataset '$1'"
            ;;
    esac
}

prior_requests=()
dataset_requests=()
kernelwizard=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prior)
            [[ $# -ge 2 ]] || die "--prior requires a name"
            prior_requests+=("$2")
            shift 2
            ;;
        --dataset)
            [[ $# -ge 2 ]] || die "--dataset requires a name"
            dataset_requests+=("$2")
            shift 2
            ;;
        --prior_all|--prior-all)
            prior_requests+=("${ALL_PRIORS[@]}")
            shift
            ;;
        --dataset_all|--dataset-all)
            dataset_requests+=("${ALL_DATASETS[@]}")
            shift
            ;;
        --kernelwizard)
            kernelwizard=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option '$1'"
            ;;
    esac
done

if [[ ${#prior_requests[@]} -eq 0 && ${#dataset_requests[@]} -eq 0 && "$kernelwizard" == false ]]; then
    usage
    exit 0
fi

for prior in "${prior_requests[@]}"; do
    download_prior "$prior"
done

for dataset in "${dataset_requests[@]}"; do
    download_dataset "$dataset"
done

if [[ "$kernelwizard" == true ]]; then
    # Auxiliary nonlinear-blur operator model.
    download_gdrive \
        'https://drive.google.com/file/d/1vRoDpIsrTRYZKsOMPNbPcMtFDpCT6Foy/view?usp=drive_link' \
        operators/bkse/experiments/pretrained/GOPRO_wVAE.pth
fi

echo "Requested downloads are ready."
