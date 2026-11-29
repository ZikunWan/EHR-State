#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat <<'EOF'
Usage: bash scripts/preprocess.sh TARGET

  mimic_iv           Build MIMIC-IV timelines and task indexes.
  eicu               Build eICU timelines and task indexes.
  joint              Build the joint adapter after mimic_iv and eicu.
  mimic_iv_clinical  Build MIMIC-IV clinical samples after joint.
  eicu_clinical      Build eICU clinical samples after joint.
  laboratory         Build MIMIC-IV laboratory caches after joint.
  biolord            Download BioLORD-2023 to training_assets.biolord.
  ehrshot            Build EHRSHOT caches after joint and biolord.
  pds [--from-sas]   Build PDS caches from normalized data or source SAS tables.
EOF
}

target="${1:-}"
if (( $# )); then
    shift
fi

case "$target" in
    -h|--help)
        usage
        exit 0
        ;;
    pds|laboratory)
        ;;
    *)
        if (( $# )); then
            usage >&2
            exit 2
        fi
        ;;
esac

case "$target" in
    mimic_iv)
        python -m ehr_state.preprocessing.mimic_iv.1_merge_patient_events
        python -m ehr_state.preprocessing.mimic_iv.2_sort_events
        python -m ehr_state.preprocessing.mimic_iv.3_combine_events
        tasks=$(python -c 'from ehr_state.datasets.mimic_iv.task_info import TASK_INFO; print(",".join(TASK_INFO))')
        python -m ehr_state.preprocessing.mimic_iv.4_generate_sample_info --tasks "$tasks"
        python -m ehr_state.preprocessing.mimic_iv.5_generate_cohorts
        ;;
    eicu)
        python -m ehr_state.preprocessing.eicu.1_generate_cohorts
        python -m ehr_state.preprocessing.eicu.2_generate_task_labels
        python -m ehr_state.preprocessing.eicu.3_generate_patient_events
        python -m ehr_state.preprocessing.eicu.4_generate_sample_info
        ;;
    joint)
        python -m ehr_state.preprocessing.build_timeline_cache
        python -m ehr_state.preprocessing.prepare_sharded_training
        python -m ehr_state.preprocessing.prepare_longitudinal_training
        ;;
    mimic_iv_clinical)
        exec python -m ehr_state.preprocessing.mimic_iv.7_prepare_downstream
        ;;
    eicu_clinical)
        exec python -m ehr_state.preprocessing.eicu.6_prepare_downstream
        ;;
    laboratory)
        exec python -m ehr_state.preprocessing.mimic_iv.build_lab_evaluation_cache --cap 0 "$@"
        ;;
    biolord|ehrshot)
        text_model=$(python -c 'from ehr_state.config import TRAIN_CONFIG, load_paths; print(load_paths(TRAIN_CONFIG, "training_assets")["biolord"])')
        if [[ "$target" == biolord ]]; then
            exec hf download FremyCompany/BioLORD-2023 --local-dir "$text_model"
        fi
        python -m ehr_state.preprocessing.ehrshot.1_generate_patient_ehr
        python -m ehr_state.preprocessing.ehrshot.2_generate_sample_info
        python -m ehr_state.preprocessing.ehrshot.3_generate_text_embeddings --stage harvest
        python -m ehr_state.preprocessing.ehrshot.4_prepare_downstream --embedding-model "$text_model"
        python -m ehr_state.preprocessing.ehrshot.5_convert_cache_age_days
        ;;
    pds)
        if (( $# > 1 )) || [[ $# == 1 && "$1" != --from-sas ]]; then
            usage >&2
            exit 2
        fi
        python -m ehr_state.preprocessing.pds.1_build_patient_timelines "$@"
        python -m ehr_state.preprocessing.pds.2_build_sae_samples "$@"
        python -m ehr_state.preprocessing.pds.3_build_training_cache --device cuda:0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac
