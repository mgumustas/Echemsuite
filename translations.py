"""
translations.py — EchemSuite UI string catalogue
Two languages: "EN" (English) and "TR" (Türkçe).

Usage:
    from translations import t, set_lang, get_lang
    t("sidebar.title")          → "⚗️ SilverstoneLab"  (active lang)
    t("sidebar.title", "TR")    → forces Turkish regardless of state
"""

import streamlit as st

_LANG_KEY = "app_lang"

# ── Active language helpers ────────────────────────────────────────────────────

def get_lang() -> str:
    """Return the currently selected language code ('EN' or 'TR')."""
    return st.session_state.get(_LANG_KEY, "EN")

def set_lang(lang: str):
    st.session_state[_LANG_KEY] = lang

def t(key: str, lang: str | None = None) -> str:
    """
    Look up a UI string by dot-separated key.
    Falls back to the key itself if not found (never crashes).
    """
    lang = lang or get_lang()
    node = _STRINGS.get(lang, _STRINGS["EN"])
    for part in key.split("."):
        if isinstance(node, dict):
            node = node.get(part, None)
        else:
            node = None
        if node is None:
            # Fallback: try English
            fallback = _STRINGS["EN"]
            for p in key.split("."):
                fallback = fallback.get(p, None) if isinstance(fallback, dict) else None
                if fallback is None:
                    break
            return fallback if isinstance(fallback, str) else key
    return node if isinstance(node, str) else key


# ── String catalogue ───────────────────────────────────────────────────────────

_STRINGS: dict = {

# ══════════════════════════════════════════════════════════════════════════════
"EN": {

"sidebar": {
    "title":       "⚗️ SilverstoneLab",
    "subtitle":    "Electrochemical Analysis Suite",
    "version":     "v3.1 — Projects · AI · Reports",
    "logout":      "🚪 Log out",
    "keepalive":   "🔁 Keep session alive",
    "projects":    "### 📁 My Projects",
    "active_proj": "Active project",
    "new_proj":    "New project name",
    "new_proj_ph": "e.g. Mn₃O₄-SPCE Study",
    "create_proj": "➕ Create project",
    "rename":      "✏️ Rename / add notes",
    "rename_lbl":  "Rename",
    "notes_lbl":   "Notes / electrode description",
    "save":        "Save",
    "export":      "💾 Export / Import project",
    "export_btn":  "⬇️ Export project (.json)",
    "import_lbl":  "📂 Import project (.json)",
    "import_btn":  "📥 Import",
    "del_proj":    "🗑️ Delete project",
    "del_confirm": "Type the project name to confirm deletion",
    "del_btn":     "🗑️ Delete permanently",
    "ai_title":    "### 🤖 AI Settings",
    "provider":    "Provider",
    "api_key":     "API Key",
    "api_ph":      "sk-...",
    "model":       "Model",
    "plot_title":  "### 🎨 Plot Settings",
    "palette":     "Color palette",
    "linewidth":   "Line width",
    "linestyle":   "Fit line style",
    "markersize":  "Marker size",
    "nav_title":   "### 🧭 Navigation",
    "csv_guide":   "📋 CSV format guide",
    "lang_label":  "🌐 Language",
},

"nav": {
    "home":        "🏠  Home",
    "cv":          "📈  CV — Scan Rate Study",
    "eis":         "🔵  EIS — Impedance",
    "ph":          "🧪  pH — Working pH",
    "cal":         "📊  Calibration & LOD/LOQ",
    "std_add":     "➕  Standard Addition",
    "select":      "🧬  Selectivity",
    "stability":   "📅  Stability",
    "surface":     "🔬  Surface Characterization",
    "dpv":         "⚡  DPV — Sensor Calibration",
    "dpv_opt":     "🔧  DPV — Optimization",
    "real":        "🧫  Real Sample Analysis",
    "lit":         "📚  Literature Comparison",
    "report":      "📄  Report",
},

"home": {
    "title":       "## ⚗️ Electrochemical Analysis Suite",
    "subtitle":    "Select a module from the sidebar or click a card below to get started.",
    "project_tip": "💡 Create or select a project in the sidebar first — all results are saved per project.",
    "no_project":  "⚠️ No project selected. Create one in the sidebar to begin.",
    "modules": {
        "cv_title":    "CV — Scan Rate",
        "cv_desc":     "Randles–Ševčík · ECSA · k⁰ · Tafel slope",
        "eis_title":   "EIS — Impedance",
        "eis_desc":    "Nyquist · Randles-CPE fit · Rct",
        "ph_title":    "pH — Working pH",
        "ph_desc":     "Ep vs pH · slope · optimum pH",
        "cal_title":   "Calibration & LOD/LOQ",
        "cal_desc":    "Linear range · LOD · LOQ · ICH Q2(R2)",
        "std_title":   "Standard Addition",
        "std_desc":    "Recovery · unknown concentration",
        "sel_title":   "Selectivity",
        "sel_desc":    "Interfering species · tolerance",
        "stab_title":  "Stability",
        "stab_desc":   "Day-to-day signal retention",
        "surf_title":  "Surface Characterization",
        "surf_desc":   "EIS · CV · SEM — modification steps",
        "dpv_title":   "DPV Calibration",
        "dpv_desc":    "Peak current · LOD/LOQ · linear range",
        "dpvopt_title":"DPV Optimization",
        "dpvopt_desc": "OFAT parameter sweeps · overlay plots",
        "real_title":  "Real Sample",
        "real_desc":   "Spike-and-recovery · matrix matching",
        "lit_title":   "Literature Comparison",
        "lit_desc":    "Scopus/OpenAlex · benchmark table",
        "rep_title":   "Report Generator",
        "rep_desc":    "PDF · Word · AI narrative",
    },
},

"common": {
    "upload_csv":   "📁 Upload CSV",
    "enter_manual": "✏️ Enter manually",
    "data_input":   "Data input",
    "run":          "▶️ Run analysis",
    "ai_interp":    "🤖 Generate AI interpretation",
    "ai_running":   "🤖 AI is thinking…",
    "dl_csv":       "⬇️ Download CSV",
    "dl_template":  "⬇️ Download CSV Template",
    "dl_results":   "⬇ Download results (ZIP)",
    "save_proj":    "💾 Save to project",
    "saved":        "✅ Saved to project",
    "no_data":      "No data yet — run the analysis first.",
    "error":        "Error",
    "success":      "Done",
    "expand_met":   "📊 Metrics",
    "analyte":      "Analyte name",
    "unit":         "Unit",
    "concentration":"Concentration",
    "current":      "Current (µA)",
    "potential":    "Potential (V)",
    "params":       "Parameters",
    "input_mode":   "Input mode",
    "plots":        "Plots",
    "results":      "Results",
    "run_analysis": "▶ Run analysis",
    "electrode":    "Electrode / analyte name",
    "saved_result": "Previous result from {} stored in this project.",
    "overwrite_warn": "⚠️ An analysis is already saved for this project. Running again will overwrite it.",
    "table_rec":    "📋 Table (recommended)",
    "data_entry":   "Data entry",
},

"cv": {
    "title":        "## 📈 CV — Scan Rate Study",
    "upload_help":  "Upload one CSV per scan rate. File name must contain the scan rate in mV/s (e.g. `50mV.csv`).",
    "scan_rates":   "Scan rates (mV/s) — comma-separated",
    "peak_type":    "Peak type",
    "anodic":       "anodic",
    "cathodic":     "cathodic",
    "results":      "#### Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"eis": {
    "title":        "## 🔵 EIS — Nyquist / Impedance",
    "upload_help":  "CSV must have columns: Freq_Hz, Zreal_Ohm, Zimag_Ohm",
    "sign":         "Z_imag sign",
    "fit_title":    "#### Equivalent Circuit Fit",
    "results":      "#### Fit Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"ph": {
    "title":        "## 🧪 pH — Working pH Optimization",
    "upload_help":  "CSV must have columns: pH, Ep_mV",
    "results":      "#### Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"cal": {
    "title":        "## 📊 Calibration & LOD/LOQ",
    "unit":         "Concentration unit",
    "runs":         "Number of replicate runs",
    "ich":          "#### ICH Q2(R2) Validation",
    "results":      "#### Calibration Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"std_add": {
    "title":        "## ➕ Standard Addition",
    "results":      "#### Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"selectivity": {
    "title":        "## 🧬 Selectivity Study",
    "threshold":    "Tolerance threshold (%)",
    "results":      "#### Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"stability": {
    "title":        "## 📅 Stability Study",
    "results":      "#### Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"surface": {
    "title":        "## 🔬 Surface Characterization",
    "electrode":    "Electrode / material name",
    "electrode_ph": "e.g. Mn₃O₄/SPCE",
    "electrode_help":"Name of the final modified electrode. Used in AI interpretation and report headings.",
    "n_steps":      "🔢 Number of comparison steps (bare included)",
    "n_steps_help": "Count the bare electrode too. Example: Bare + GO + AuNP + Aptamer = 4 steps.",
    "step_lbl":     "Step {}",
    "tabs": {
        "summary":  "📊 Summary / Rct & Ipa",
        "eis":      "⚡ EIS Nyquist",
        "cv":       "🌊 CV Comparison",
        "sem":      "🖼️ SEM Images",
    },
    "summary": {
        "title":        "#### Rct and Ipa — Step-by-Step Comparison",
        "caption":      "Enter Rct (EIS) and Ipa (CV) for each step. Step 1 (bare) is used as reference.",
        "autofill_btn": "🔗 Import Rct values from EIS module",
        "autofill_ok":  "ℹ️ EIS module has {} electrodes — matches step count.",
        "autofill_mismatch": "ℹ️ EIS module has {} electrodes but step count is {} — mismatch.",
        "rct_lbl":      "Rct — {} (Ω)",
        "ipa_lbl":      "Ipa — {} (µA)",
        "ipc_lbl":      "Ipc — {} (µA)",
        "table_title":  "**📊 Comparison Table**",
        "col_step":     "Step",
        "col_rct":      "Rct (Ω)",
        "col_drct":     "ΔRct (%)",
        "col_ipa":      "Ipa (µA)",
        "col_dipa":     "ΔIpa (%)",
        "col_ratio":    "Ipc/Ipa",
        "ref":          "— (ref)",
        "chart_rct":    "Rct Progression",
        "chart_ipa":    "Ipa Progression",
    },
    "eis": {
        "title":    "#### EIS Nyquist — All Steps",
        "caption":  "Upload a CSV (Z_real, -Z_imag columns) for each step.",
        "no_data":  "💡 Upload a CSV for at least one step to show the Nyquist plot.",
    },
    "cv": {
        "title":    "#### CV Comparison — All Steps",
        "caption":  "Upload a CV CSV (Potential_V, Current_uA columns) for each step.",
        "no_data":  "💡 Upload a CSV for at least one step to show the CV overlay.",
    },
    "sem": {
        "title":    "#### SEM / FESEM Images",
        "caption":  "Upload one image per modification step (PNG/JPG/TIF).",
        "note_lbl": "SEM observation note (optional)",
        "note_ph":  "e.g. GO nanosheets visible at step 2. AuNPs show clustered distribution at step 3.",
    },
    "ai_section":   "### 🤖 AI Interpretation",
    "ai_caption":   "Generate a publication-ready interpretation of the surface characterization results.",
    "ai_metrics":   "📊 Metrics sent to AI",
    "ai_no_data":   "💡 Enter Rct / Ipa values in the Summary tab or add a SEM note — then you can generate an AI interpretation.",
    "ai_sem_note":  "🖼️ {} SEM image(s) will be sent to AI",
    "ai_result":    "#### 📝 AI Commentary",
},

"dpv": {
    "title":          "## ⚡ DPV — Sensor Calibration",
    "results":        "#### Results",
    "ai_section":     "### 🤖 AI Interpretation",
    "emin":           "Peak window E min (V)",
    "emax":           "Peak window E max (V)",
    "peak_type":      "Peak type",
    "conc_unit":      "Concentration unit",
    "analyte":        "Analyte name",
    "upload_header":  "#### 1. Upload DPV files (one per concentration)",
    "upload_lbl":     "Select all DPV CSV files at once",
    "assign_header":  "#### 2. Assign concentrations & verify peaks",
    "manual_expander":"📝 Or enter data manually (no files needed)",
    "n_points":       "Number of points",
    "calib_header":   "#### 3. Calibration curve & results",
    "ai_header":      "#### 4. AI Interpretation",
    "need_3pts":      "💡 Assign concentrations to all files (must be > 0) and ensure at least 3 points.",
    "need_files":     "💡 Upload DPV CSV files above or enter data manually to begin.",
},

"dpv_opt": {
    "title":          "## 🔧 DPV — Parameter Optimization",
    "results":        "#### Results",
    "ai_section":     "### 🤖 AI Interpretation",
    "param_sel":      "Parameter to optimize",
    "save_run":       "💾 Save this optimization run",
},

"real": {
    "title":          "## 🧫 Real Sample Analysis",
    "results":        "#### Results",
    "ai_section":     "### 🤖 AI Interpretation",
    "analyte":        "Analyte",
    "unit":           "Unit",
    "matrix":         "Sample matrix",
    "data_header":    "#### Sample data entry",
    "n_samples":      "Number of samples",
    "input_mode":     "Input mode",
    "mode_conc":      "Concentration (direct)",
    "mode_curr":      "Current → back-calculate",
    "ai_header":      "#### AI Interpretation",
    "no_rows":        "💡 Fill at least one row (spiked and found concentrations both > 0).",
},

"lit": {
    "title":        "## 📚 Literature Comparison",
    "results":      "#### Results",
    "ai_section":   "### 🤖 AI Interpretation",
},

"report": {
    "title":         "## 📄 Report Generator",
    "type":          "Report type",
    "lang":          "Report language",
    "generate":     "🖨️ Generate Report",
    "dl_pdf":       "⬇️ Download PDF",
    "dl_word":      "⬇️ Download Word",
},

},  # end EN

# ══════════════════════════════════════════════════════════════════════════════
"TR": {

"sidebar": {
    "title":       "⚗️ SilverstoneLab",
    "subtitle":    "Elektrokimyasal Analiz Platformu",
    "version":     "v3.1 — Projeler · AI · Raporlar",
    "logout":      "🚪 Çıkış yap",
    "keepalive":   "🔁 Oturumu açık tut",
    "projects":    "### 📁 Projelerim",
    "active_proj": "Aktif proje",
    "new_proj":    "Yeni proje adı",
    "new_proj_ph": "ör. Mn₃O₄-SPCE Çalışması",
    "create_proj": "➕ Proje oluştur",
    "rename":      "✏️ Yeniden adlandır / notlar",
    "rename_lbl":  "Yeniden adlandır",
    "notes_lbl":   "Notlar / elektrot açıklaması",
    "save":        "Kaydet",
    "export":      "💾 Proje dışa/içe aktar",
    "export_btn":  "⬇️ Projeyi dışa aktar (.json)",
    "import_lbl":  "📂 Proje içe aktar (.json)",
    "import_btn":  "📥 İçe aktar",
    "del_proj":    "🗑️ Projeyi sil",
    "del_confirm": "Silmeyi onaylamak için proje adını yazın",
    "del_btn":     "🗑️ Kalıcı olarak sil",
    "ai_title":    "### 🤖 AI Ayarları",
    "provider":    "Sağlayıcı",
    "api_key":     "API Anahtarı",
    "api_ph":      "sk-...",
    "model":       "Model",
    "plot_title":  "### 🎨 Grafik Ayarları",
    "palette":     "Renk paleti",
    "linewidth":   "Çizgi kalınlığı",
    "linestyle":   "Fit çizgi stili",
    "markersize":  "İşaretçi boyutu",
    "nav_title":   "### 🧭 Navigasyon",
    "csv_guide":   "📋 CSV format rehberi",
    "lang_label":  "🌐 Dil",
},

"nav": {
    "home":        "🏠  Ana Sayfa",
    "cv":          "📈  CV — Tarama Hızı",
    "eis":         "🔵  EIS — Empedans",
    "ph":          "🧪  pH — Çalışma pH'ı",
    "cal":         "📊  Kalibrasyon & LOD/LOQ",
    "std_add":     "➕  Standart Ekleme",
    "select":      "🧬  Seçicilik",
    "stability":   "📅  Kararlılık",
    "surface":     "🔬  Yüzey Karakterizasyonu",
    "dpv":         "⚡  DPV — Sensör Kalibrasyonu",
    "dpv_opt":     "🔧  DPV — Optimizasyon",
    "real":        "🧫  Gerçek Numune Analizi",
    "lit":         "📚  Literatür Karşılaştırması",
    "report":      "📄  Rapor",
},

"home": {
    "title":       "## ⚗️ Elektrokimyasal Analiz Platformu",
    "subtitle":    "Başlamak için soldaki menüden bir modül seçin veya aşağıdaki kartlara tıklayın.",
    "project_tip": "💡 Önce soldaki panelden bir proje oluşturun veya seçin — tüm sonuçlar proje bazında kaydedilir.",
    "no_project":  "⚠️ Proje seçilmedi. Başlamak için sol panelden bir proje oluşturun.",
    "modules": {
        "cv_title":    "CV — Tarama Hızı",
        "cv_desc":     "Randles–Ševčík · ECSA · k⁰ · Tafel eğimi",
        "eis_title":   "EIS — Empedans",
        "eis_desc":    "Nyquist · Randles-CPE fit · Rct",
        "ph_title":    "pH — Çalışma pH'ı",
        "ph_desc":     "Ep vs pH · eğim · optimum pH",
        "cal_title":   "Kalibrasyon & LOD/LOQ",
        "cal_desc":    "Doğrusal aralık · LOD · LOQ · ICH Q2(R2)",
        "std_title":   "Standart Ekleme",
        "std_desc":    "Geri kazanım · bilinmeyen konsantrasyon",
        "sel_title":   "Seçicilik",
        "sel_desc":    "Girişen türler · tolerans",
        "stab_title":  "Kararlılık",
        "stab_desc":   "Günden güne sinyal korunumu",
        "surf_title":  "Yüzey Karakterizasyonu",
        "surf_desc":   "EIS · CV · SEM — modifikasyon adımları",
        "dpv_title":   "DPV Kalibrasyonu",
        "dpv_desc":    "Pik akımı · LOD/LOQ · doğrusal aralık",
        "dpvopt_title":"DPV Optimizasyonu",
        "dpvopt_desc": "OFAT parametre taraması · üst üste grafikler",
        "real_title":  "Gerçek Numune",
        "real_desc":   "Ekleme-geri kazanım · matris eşleştirme",
        "lit_title":   "Literatür Karşılaştırması",
        "lit_desc":    "Scopus/OpenAlex · kıyaslama tablosu",
        "rep_title":   "Rapor Oluşturucu",
        "rep_desc":    "PDF · Word · AI anlatısı",
    },
},

"common": {
    "upload_csv":   "📁 CSV Yükle",
    "enter_manual": "✏️ Manuel giriş",
    "data_input":   "Veri girişi",
    "run":          "▶️ Analizi çalıştır",
    "ai_interp":    "🤖 AI yorumu üret",
    "ai_running":   "🤖 AI düşünüyor…",
    "dl_csv":       "⬇️ CSV indir",
    "dl_template":  "⬇️ CSV Şablonu indir",
    "dl_results":   "⬇ Sonuçları indir (ZIP)",
    "save_proj":    "💾 Projeye kaydet",
    "saved":        "✅ Projeye kaydedildi",
    "no_data":      "Henüz veri yok — önce analizi çalıştırın.",
    "error":        "Hata",
    "success":      "Tamamlandı",
    "expand_met":   "📊 Metrikler",
    "analyte":      "Analit adı",
    "unit":         "Birim",
    "concentration":"Konsantrasyon",
    "current":      "Akım (µA)",
    "potential":    "Potansiyel (V)",
    "params":       "Parametreler",
    "input_mode":   "Giriş modu",
    "plots":        "Grafikler",
    "results":      "Sonuçlar",
    "run_analysis": "▶ Analizi çalıştır",
    "electrode":    "Elektrot / analit adı",
    "saved_result": "{} tarihli önceki sonuç bu projede kayıtlı.",
    "overwrite_warn": "⚠️ Bu proje için kayıtlı bir analiz zaten var. Tekrar çalıştırmak üzerine yazar.",
    "table_rec":    "📋 Tablo (önerilen)",
    "data_entry":   "Veri girişi",
},

"cv": {
    "title":        "## 📈 CV — Tarama Hızı Çalışması",
    "upload_help":  "Her tarama hızı için bir CSV yükleyin. Dosya adı tarama hızını içermeli (ör. `50mV.csv`).",
    "scan_rates":   "Tarama hızları (mV/s) — virgülle ayırın",
    "peak_type":    "Pik türü",
    "anodic":       "anodik",
    "cathodic":     "katodik",
    "results":      "#### Sonuçlar",
    "ai_section":   "### 🤖 AI Yorumu",
},

"eis": {
    "title":        "## 🔵 EIS — Nyquist / Empedans",
    "upload_help":  "CSV şu sütunları içermeli: Freq_Hz, Zreal_Ohm, Zimag_Ohm",
    "sign":         "Z_imag işareti",
    "fit_title":    "#### Eşdeğer Devre Fit",
    "results":      "#### Fit Sonuçları",
    "ai_section":   "### 🤖 AI Yorumu",
},

"ph": {
    "title":        "## 🧪 pH — Çalışma pH'ı Optimizasyonu",
    "upload_help":  "CSV şu sütunları içermeli: pH, Ep_mV",
    "results":      "#### Sonuçlar",
    "ai_section":   "### 🤖 AI Yorumu",
},

"cal": {
    "title":        "## 📊 Kalibrasyon & LOD/LOQ",
    "unit":         "Konsantrasyon birimi",
    "runs":         "Tekrar sayısı",
    "ich":          "#### ICH Q2(R2) Validasyon",
    "results":      "#### Kalibrasyon Sonuçları",
    "ai_section":   "### 🤖 AI Yorumu",
},

"std_add": {
    "title":        "## ➕ Standart Ekleme",
    "results":      "#### Sonuçlar",
    "ai_section":   "### 🤖 AI Yorumu",
},

"selectivity": {
    "title":        "## 🧬 Seçicilik Çalışması",
    "threshold":    "Tolerans eşiği (%)",
    "results":      "#### Sonuçlar",
    "ai_section":   "### 🤖 AI Yorumu",
},

"stability": {
    "title":        "## 📅 Kararlılık Çalışması",
    "results":      "#### Sonuçlar",
    "ai_section":   "### 🤖 AI Yorumu",
},

"surface": {
    "title":        "## 🔬 Yüzey Karakterizasyonu",
    "electrode":    "Elektrot / malzeme adı",
    "electrode_ph": "ör. Mn₃O₄/SPCE",
    "electrode_help":"Son modifiye elektrodun adı. AI yorumunda ve rapor başlıklarında kullanılır.",
    "n_steps":      "🔢 Karşılaştırma adımı sayısı (bare dahil)",
    "n_steps_help": "Bare elektrodu da sayın. Örnek: Bare + GO + AuNP + Aptamer = 4 adım.",
    "step_lbl":     "Adım {}",
    "tabs": {
        "summary":  "📊 Özet / Rct & Ipa",
        "eis":      "⚡ EIS Nyquist",
        "cv":       "🌊 CV Karşılaştırma",
        "sem":      "🖼️ SEM Görüntüleri",
    },
    "summary": {
        "title":        "#### Rct ve Ipa — Adım Adım Karşılaştırma",
        "caption":      "Her adım için Rct (EIS) ve Ipa (CV) değerlerini girin. Adım 1 (bare) referans olarak kullanılır.",
        "autofill_btn": "🔗 EIS modülünden Rct değerlerini içe aktar",
        "autofill_ok":  "ℹ️ EIS analizinde {} elektrot var — adım sayısıyla eşleşiyor.",
        "autofill_mismatch": "ℹ️ EIS modülünde {} elektrot mevcut ama adım sayısı ({}) ile eşleşmiyor.",
        "rct_lbl":      "Rct — {} (Ω)",
        "ipa_lbl":      "Ipa — {} (µA)",
        "ipc_lbl":      "Ipc — {} (µA)",
        "table_title":  "**📊 Karşılaştırma Tablosu**",
        "col_step":     "Adım",
        "col_rct":      "Rct (Ω)",
        "col_drct":     "ΔRct (%)",
        "col_ipa":      "Ipa (µA)",
        "col_dipa":     "ΔIpa (%)",
        "col_ratio":    "Ipc/Ipa",
        "ref":          "— (ref)",
        "chart_rct":    "Rct İlerlemesi",
        "chart_ipa":    "Ipa İlerlemesi",
    },
    "eis": {
        "title":    "#### EIS Nyquist — Tüm Adımlar",
        "caption":  "Her adım için CSV yükleyin (Z_real ve -Z_imag sütunları).",
        "no_data":  "💡 Nyquist grafiği için en az bir adıma CSV yükleyin.",
    },
    "cv": {
        "title":    "#### CV Karşılaştırma — Tüm Adımlar",
        "caption":  "Her adım için CV CSV yükleyin (Potential_V, Current_uA sütunları).",
        "no_data":  "💡 CV grafiği için en az bir adıma CSV yükleyin.",
    },
    "sem": {
        "title":    "#### SEM / FESEM Görüntüleri",
        "caption":  "Her modifikasyon adımı için bir görüntü yükleyin (PNG/JPG/TIF).",
        "note_lbl": "SEM gözlem notu (opsiyonel)",
        "note_ph":  "Ör. GO nanoyaprakları adım 2'de görünür. AuNP'ler adım 3'te kümelenmiş dağılım gösteriyor.",
    },
    "ai_section":   "### 🤖 AI Yorumu",
    "ai_caption":   "Yüzey karakterizasyon verilerinin yayına hazır yorumunu üret.",
    "ai_metrics":   "📊 AI'ya gönderilecek metrikler",
    "ai_no_data":   "💡 Özet tabında Rct / Ipa değerlerini girin ya da SEM notu ekleyin — ardından AI yorumu üretebilirsiniz.",
    "ai_sem_note":  "🖼️ {} SEM görüntüsü AI'ya gönderilecek",
    "ai_result":    "#### 📝 AI Yorumu",
},

"dpv": {
    "title":          "## ⚡ DPV — Sensör Kalibrasyonu",
    "results":        "#### Sonuçlar",
    "ai_section":     "### 🤖 AI Yorumu",
    "emin":           "Tepe penceresi E min (V)",
    "emax":           "Tepe penceresi E max (V)",
    "peak_type":      "Tepe türü",
    "conc_unit":      "Konsantrasyon birimi",
    "analyte":        "Analit adı",
    "upload_header":  "#### 1. DPV dosyalarını yükle (her konsantrasyon için bir dosya)",
    "upload_lbl":     "Tüm DPV CSV dosyalarını seç",
    "assign_header":  "#### 2. Konsantrasyonları ata & tepeleri doğrula",
    "manual_expander":"📝 Manuel giriş (dosya gerekmez)",
    "n_points":       "Nokta sayısı",
    "calib_header":   "#### 3. Kalibrasyon eğrisi & sonuçlar",
    "ai_header":      "#### 4. AI Yorumu",
    "need_3pts":      "💡 Tüm dosyalara konsantrasyon ata (> 0 olmalı) ve en az 3 nokta gir.",
    "need_files":     "💡 Yukarıdan DPV CSV dosyası yükle veya manuel giriş yap.",
},

"dpv_opt": {
    "title":          "## 🔧 DPV — Parametre Optimizasyonu",
    "results":        "#### Sonuçlar",
    "ai_section":     "### 🤖 AI Yorumu",
    "param_sel":      "Optimize edilecek parametre",
    "save_run":       "💾 Bu optimizasyon çalışmasını kaydet",
},

"real": {
    "title":          "## 🧫 Gerçek Numune Analizi",
    "results":        "#### Sonuçlar",
    "ai_section":     "### 🤖 AI Yorumu",
    "analyte":        "Analit",
    "unit":           "Birim",
    "matrix":         "Numune matrisi",
    "data_header":    "#### Numune verisi girişi",
    "n_samples":      "Numune sayısı",
    "input_mode":     "Giriş modu",
    "mode_conc":      "Konsantrasyon (doğrudan)",
    "mode_curr":      "Akım → geri hesapla",
    "ai_header":      "#### AI Yorumu",
    "no_rows":        "💡 En az bir satırı doldurun (eklenen ve bulunan konsantrasyon > 0 olmalı).",
},

"lit": {
    "title":        "## 📚 Literatür Karşılaştırması",
    "results":      "#### Sonuçlar",
    "ai_section":   "### 🤖 AI Yorumu",
},

"report": {
    "title":         "## 📄 Rapor Oluşturucu",
    "type":          "Rapor türü",
    "lang":          "Rapor dili",
    "generate":      "🖨️ Rapor Oluştur",
    "dl_pdf":        "⬇️ PDF İndir",
    "dl_word":       "⬇️ Word İndir",
},

},  # end TR

}  # end _STRINGS
