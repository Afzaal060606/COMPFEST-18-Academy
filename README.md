# Seleksi Data Science Academy — COMPFEST 18

Prediksi kandungan organik tanah (`property_organic_content`) berdasarkan data geografis dan representasi spektral, untuk seleksi tahap Kaggle Competition (bobot 10%) + Research Questions (bobot 90%) program Data Science Academy COMPFEST 18.

- **Kompetisi:** [Seleksi Data Science Academy COMPFEST 18](https://www.kaggle.com/competitions/seleksi-data-science-academy-compfest-18)
- **Metrik evaluasi:** RMSE
- **Tim:** 4 orang (sesuai ketentuan DSA — 1 ketua + 2 anggota tim Kaggle, dikerjakan kolaboratif)
- **Batas submission:** 3x/hari per tim

---

## Daftar Isi

1. [Ringkasan Dataset](#ringkasan-dataset)
2. [Temuan Kunci dari EDA](#temuan-kunci-dari-eda)
3. [Notebook 1 — `main.ipynb` (Baseline)](#notebook-1--mainipynb-baseline)
4. [Notebook 2 — `main#2.ipynb` (Ensemble + Multi-seed)](#notebook-2--main2ipynb-ensemble--multi-seed)
5. [Strategi yang Dicoba dan Ditolak](#strategi-yang-dicoba-dan-ditolak)
6. [Riwayat Skor Submission](#riwayat-skor-submission)
7. [Cara Menjalankan](#cara-menjalankan)
8. [Struktur Fitur Final](#struktur-fitur-final)
9. [Catatan untuk Kolaborator](#catatan-untuk-kolaborator)

---

## Ringkasan Dataset

| | |
|---|---|
| Train | 11.210 baris × 52 kolom |
| Test | 2.670 baris × 51 kolom |
| Target | `property_organic_content` (kontinu, right-skewed, skew ≈ 2.03, rentang 2.16–195.23) |
| Fitur kunci | `spectral_band_A_PC_1..15` (fisik, lengkap), `spectral_band_B_PC_1..15` (kimia/MIR, banyak hilang), data geografis (`geo_zone_macro/meso/micro`, lat/long), data kimiawi tanah (cation, CEC, acidity), kategorikal (`biome`, `land_cover_type`, `parent_rock_type`, `source_id`) |
| Asal data | Berdasarkan nama biome (Mata Atlântica, Cerrado, Amazônia, Caatinga) — dataset tanah Brasil |

## Temuan Kunci dari EDA

Ini fondasi semua keputusan strategi di kedua notebook — **wajib dibaca sebelum mengubah pipeline**.

1. **Missingness BUKAN acak (MNAR), tapi terstruktur per `source_id` (lab asal sampel).**
   - `spectral_band_B` hilang 84.9% di train, 88.8% di test — tapi per-lab: beberapa source 100% punya (Source_34/19/05/35), banyak source 0% punya (Source_20/36/46).
   - Pola sama berlaku untuk `latitude/longitude` (79% hilang), `property_acidity_index` (75% hilang).
   - Implikasi: imputasi global (mean/median) salah arah — gunakan native NaN handling (GBDT) + fitur indikator missingness.

2. **Flag `has_band_B_spectrum` tidak 100% akurat.** Ada ±470 baris di mana flag bilang "NO" tapi data band B sebenarnya ada. Kami pakai `is_band_B_actual = spectral_band_B_PC_1.notna()` sebagai sumber kebenaran, bukan flag mentah.

3. **`sampling_depth_cm` konstan** (`"0-20"` untuk semua 11.210 baris) — tidak informatif, dibuang dari fitur.

4. **32 dari 35 `source_id` di test juga muncul di train** — domain shift antar source kecil, tapi rawan leakage di validasi acak.

5. **Target right-skewed** (skew 2.03, outlier sampai 195) — relevan untuk pemilihan metrik & transformasi target.

## Notebook 1 — `main.ipynb` (Baseline)

**Strategi inti:** native NaN handling (LightGBM) + fitur agregat per `source_id` (non-target, bebas leakage) + dual validasi (GroupKFold vs RandomKFold) untuk mendeteksi seberapa besar model bersandar pada identitas lab.

**Alur:** Setup → Akuisisi Data → Preprocessing (4 tahap: audit missing → feature engineering per baris → agregat source → matriks fitur final) → Main Model (LightGBM + PLS Regression sebagai pembanding chemometrics) → Evaluation (GroupKFold vs RandomKFold, log1p vs raw target, blending) → Submit.

**Temuan penting dari notebook ini:**
- **Gap GroupKFold (18.06) vs RandomKFold (11.59) ≈ 6.4 RMSE** — bukti bahwa model jauh lebih akurat saat lab/source-nya sudah dikenal. Public leaderboard ternyata **rezim Random-like** (32/35 source test sudah ada di train), bukan Group-like.
- `log1p(target)` sedikit lebih baik dari target mentah (18.06 vs 18.34 pada GroupKFold).
- **PLS Regression kalah** dari LightGBM (20.71 vs 18.06) — blend optimal memberi bobot 100% ke LightGBM. PLS murni mengandalkan spektral, tidak melihat sinyal dominan (identitas lab/kategorikal).
- Setelah Optuna tuning (40 trial, objective = RandomKFold OOF): **OOF final 11.53**, params: `learning_rate≈0.015, num_leaves=84, min_child_samples=86, subsample≈0.89, colsample_bytree≈0.56`.

## Notebook 2 — `main#2.ipynb` (Ensemble + Multi-seed)

**Perubahan dari Notebook 1:**
- **Feature engineering ditambah (level "V2"):** statistik ringkas blok spektral A (`specA_mean/std/range/absmax`) + agregat per `geo_zone_meso` dan `geo_zone_micro` (selain agregat per source yang sudah ada).
- **Multi-model ensemble:** LightGBM (tuned, multi-seed bagging 5 seed) + XGBoost + CatBoost, dengan native NaN handling di ketiganya.
- **Bobot blend dicari lewat OOF** (grid search 3 bobot, bukan ditentukan manual).

**Hasil & insight kunci (lihat juga bagian "Strategi yang Dicoba dan Ditolak" — penting):**

| Model | OOF RMSE (RandomKFold) |
|---|---|
| LightGBM (tuned, multi-seed) | **11.55** (terkuat) |
| XGBoost | 11.66 |
| CatBoost | 11.90 (terlemah) |
| **Blend 3-model** | **~11.52** (bobot ≈ LGB 0.65 / XGB 0.25 / Cat 0.10) |

**Korelasi residual antar model: 0.93–0.98** (sangat tinggi). Ini menjelaskan kenapa gain ensemble kecil (~0.03–0.05 RMSE saja): ketiganya adalah keluarga GBDT yang melihat fitur identik, sehingga membuat kesalahan di tempat yang hampir sama. Diversitas sejati di dataset ini **tidak** datang dari menambah model GBDT lain.

## Strategi yang Dicoba dan Ditolak

Bagian ini penting supaya tidak ada yang mengulang eksperimen yang sudah terbukti gagal.

### ❌ Model spesialis untuk `spectral_band_B` ("Band B Specialist")

**Hipotesis awal:** band B = sinyal kimia murni, paling prediktif, tapi cuma 15% sampel punya → latih model khusus (PLS / GBDT kecil) untuk subset itu, lalu blend dengan model generalis.

**Hasil uji empiris — hipotesis ini DITOLAK oleh data:**

| | RMSE pada subset band B (1.694 baris) |
|---|---|
| Model generalis (LightGBM) | 13.29 |
| PLS spesialis | **25.58** (jauh lebih buruk) |
| LightGBM spesialis | 13.93 (lebih buruk dari generalis) |
| Blend gen + spesialis terbaik | turun OOF global cuma **+0.01** (praktis nol) |

**Kenapa gagal:** (1) model generalis sudah memakai fitur band B secara native — informasinya tidak tersembunyi; (2) subset 1.694 baris terlalu kecil dibanding 11.210 baris generalis, varians tinggi; (3) PLS buta terhadap `source_id`/kategorikal, padahal di situ sinyal dominan dataset ini berada; (4) subset band B justru *lebih sulit* diprediksi (RMSE generalis di subset = 13.29 > RMSE global 11.56) — band B tidak menebus kesulitan intrinsiknya.

**Kesimpulan:** jangan bangun arsitektur hierarkis berbasis band B. Biarkan band B jadi fitur biasa (native NaN) di model generalis.

### ❌ Feature engineering spektral lanjutan (interaksi A×B, statistik blok B, rasio energi)

**Diuji:** menambah `specB_mean/std/range`, interaksi `spectral_band_A_PC_i × spectral_band_B_PC_i`, dan `energy_ratio_AB`.

**Hasil:** OOF **memburuk** dari 11.78 → 11.80. Sebab: cakupan band B cuma ~15% (NaN untuk sisanya, sinyal encer), dan PC sudah hasil PCA (terdekorelasi) sehingga interaksi linear antar-PC jarang menambah informasi baru — GBDT sudah menangkap interaksi semacam ini secara implisit lewat split.

**Kesimpulan:** fitur level ini **tidak dipakai**. Feature engineering dihentikan di level "V2" (statistik blok A + agregat source/geo saja) — terbukti netral/aman, tidak mengganggu performa.

### ❌ Target encoding (mean target per `source_id` / `geo_zone_meso`)

**Diuji:** CV-safe target encoding (K-fold + smoothing) sebagai fitur tambahan.

**Hasil:** GroupKFold OOF memburuk dari 18.06 → 18.73. Sebab: saat source di-hold-out di GroupKFold, encoding-nya jatuh ke global mean → menambah noise, bukan sinyal, untuk source yang benar-benar baru.

**Kesimpulan:** gunakan `source_id` sebagai kategori native di model (biar GBDT belajar sendiri), **jangan** target-encode manual.

## Riwayat Skor Submission

| Submission | Strategi | OOF (Random) | Public LB | Rank (saat submit) |
|---|---|---|---|---|
| `submission.csv` | LightGBM baseline, prediksi versi GroupKFold | 18.06 | 13.82084 | ~36 |
| `submission_v2.csv` | LightGBM + Optuna tuning, prediksi RandomKFold | 11.53 | 12.51742 | ~30 |
| `submission_v3.csv` | Ensemble 3-model + multi-seed (Notebook 2) | ~11.52 | *(menunggu hasil)* | — |

**Insight kalibrasi OOF↔LB:** gap konsisten ~0.9–1.0 poin RMSE antara OOF lokal dan skor publik. Ini wajar (bukan tanda overfit parah) — bersumber dari bias seleksi Optuna (memilih best-of-N trial), sedikit kontaminasi fitur agregat (dihitung dari seluruh train sebelum split CV), dan beberapa source langka bertarget ekstrem di test yang sampelnya sedikit di train.

## Cara Menjalankan

1. Pastikan struktur folder data:
   ```
   <root>/seleksi-data-science-academy-compfest-18/
     ├── train.csv
     ├── test.csv
     └── sample_submission.csv
   ```
2. Sesuaikan `LOCAL_DIR` di sel `[SETUP]` masing-masing notebook ke path lokal kamu.
3. Install dependency (sel pertama notebook): `lightgbm`, `xgboost`, `catboost`, `scikit-learn`, `optuna`.
4. Jalankan **Restart Kernel & Run All** dari atas — semua sel saling bergantung secara berurutan.
5. Output akhir: `submission.csv` (Notebook 1) / `submission_v3.csv` (Notebook 2), siap diunggah ke Kaggle.

> Notebook didesain otomatis mendeteksi environment Kaggle vs lokal lewat pengecekan `KAGGLE_DIR`/`LOCAL_DIR`, jadi bisa dipindah ke Kaggle Notebook (GPU) tanpa ubah kode.

## Struktur Fitur Final (Notebook 2, ~67–78 fitur)

| Kategori | Contoh fitur | Sumber |
|---|---|---|
| Spektral mentah | `spectral_band_A_PC_1..15`, `spectral_band_B_PC_1..15` | Dataset asli |
| Statistik spektral A | `specA_mean/std/range/absmax` | Engineered (V2) |
| Indikator missingness | `is_band_B_actual`, `is_latlong_missing`, `is_acidity_missing`, `missing_block_count`, `flag_mismatch` | Engineered |
| Kimiawi tanah | `ratio_Ca_Mg`, `base_saturation`, `ratio_particle` | Engineered |
| Agregat per `source_id` | `src_bandB_coverage`, `src_mean_cation_Ca`, `src_count`, dst. (non-target, bebas leakage) | Engineered |
| Agregat per geo zone | `geo_zone_meso_mean_Ca`, `geo_zone_micro_mean_CEC`, dst. | Engineered |
| Kategorikal native | `source_id`, `biome`, `land_cover_type`, `parent_rock_type`, `geo_zone_macro/meso/micro`, `sampling_strategy` | Dataset asli (encoded native, bukan target encoding) |
| **Dibuang** | `sampling_depth_cm` (konstan), `has_band_A_spectrum` (konstan), `has_band_B_spectrum` (flag tidak akurat, diganti `is_band_B_actual`) | — |

## Catatan untuk Kolaborator

- **Validasi selalu dual:** GroupKFold (estimasi jujur, source benar-benar baru) **dan** RandomKFold (proxy public leaderboard). Jangan optimasi hanya berdasarkan satu angka.
- **Jangan ulangi eksperimen di bagian "Strategi yang Dicoba dan Ditolak"** tanpa pendekatan baru — semuanya sudah diuji dengan bukti OOF di atas.
- **Bobot terbesar penilaian seleksi ada di 10 Research Questions (90%)**, bukan leaderboard Kaggle (10%). Seluruh temuan EDA di README ini (missingness MNAR per source, gap Group/Random, alasan PLS gagal, dll.) adalah bukti empiris yang langsung relevan untuk menjawab soal-soal tersebut — gunakan ulang, jangan analisis dari nol.
- Constraint kompetisi: dilarang automasi model (AutoML) dan data eksternal untuk submission aktual (boleh dibahas hipotetis di Research Question terkait).
