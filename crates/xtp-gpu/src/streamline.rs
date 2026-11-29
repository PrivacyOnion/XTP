// SPDX-License-Identifier: GPL-3.0-or-later
// Ported from trustno1-coder/VIctory-NVIDIA (`crates/victory-gpu/src/streamline.rs` and `crates/victory-gpu/src/external.rs`, GPL-3.0).

//! NVIDIA DLSS Super Resolution, DLSS Frame Generation (2x-6x), and AMD FSR 3
//! Frame Generation loaded at run time from user-provided folders; opt-in and
//! off by default.
//!
//! Environment variables:
//! - `XTP_DLSS=1`: replaces the title's FidelityFX upscale dispatches with
//!   DLSS Super Resolution. `XTP_DLSS_MODE` (`dlaa`, `quality`, `balanced`,
//!   `performance`, `ultraperformance`) and `XTP_DLSS_PRESET` (`default`, `e`,
//!   `f`, `j`, `k`, `l`, `m`) configure defaults/model selection.
//! - `XTP_FRAMEGEN=1`: creates the direct queue and swap chain through
//!   Streamline proxies and generates intermediate frames (`XTP_FRAMEGEN_X=2..6`,
//!   default `2`, clamped to GPU capability).
//! - `XTP_FSR_FRAMEGEN=1`: uses AMD FidelityFX FSR 3 frame generation when DLSS
//!   Frame Generation is not running.
//! - `XTP_STREAMLINE_DIR`: folder with `sl.interposer.dll` and Streamline/NGX
//!   plugins (default: `streamline` next to `xtp.exe`).
//! - `XTP_FIDELITYFX_DIR`: folder with `amd_fidelityfx_loader_dx12.dll` and
//!   `amd_fidelityfx_framegeneration_dx12.dll` (default: `fidelityfx` next to
//!   `xtp.exe`).

#![allow(clippy::not_unsafe_ptr_arg_deref)]

pub(crate) mod abi;
pub(crate) mod fsr;
pub mod plan;

pub use plan::Mode;

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

use crate::object::This;

const INTERPOSER: &str = "sl.interposer.dll";
const PROJECT_ID: &CStr = c"6f0d7b2e-3a41-4c1e-9b57-2d8e4f1a9c30";
const ENGINE_VERSION: &CStr = c"XTP 0.1";
const VIEWPORT_DLSS: u32 = 1;
const VIEWPORT_FG: u32 = 0;

/// User configuration read once from environment variables.
#[derive(Clone, Debug)]
pub struct Asked {
    pub dlss: bool,
    pub framegen: bool,
    pub mode: Mode,
    pub preset: u32,
    pub dir: PathBuf,
    pub jitter: [f32; 2],
    pub mvec: [f32; 2],
    pub reactive: bool,
    pub log_dir: Option<PathBuf>,
    pub hudless: bool,
    pub present_hook: bool,
    pub fsr_framegen: bool,
    pub fidelityfx_dir: PathBuf,
}

impl Asked {
    pub fn from_env() -> Result<Self, String> {
        let var = |name: &str| std::env::var(name).ok();
        let on = |name: &str| var(name).is_some_and(|v| v.trim() == "1");
        let framegen = on("XTP_FRAMEGEN");
        let fsr_framegen = fsr::asked_from_env();
        let mode = match var("XTP_DLSS_MODE") {
            Some(name) => Mode::from_name(&name).ok_or_else(|| {
                format!(
                    "XTP_DLSS_MODE={name}: expected dlaa, quality, balanced, performance, or ultraperformance"
                )
            })?,
            None if (framegen || fsr_framegen) && !on("XTP_DLSS") => Mode::Dlaa,
            None => Mode::Quality,
        };
        let preset = match var("XTP_DLSS_PRESET") {
            Some(name) => plan::preset(&name).ok_or_else(|| {
                format!("XTP_DLSS_PRESET={name}: expected default, e, f, j, k, l, or m")
            })?,
            None => 0,
        };
        let default_dir = std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|d| d.join("streamline")))
            .unwrap_or_else(|| PathBuf::from("streamline"));
        Ok(Asked {
            dlss: on("XTP_DLSS"),
            framegen,
            mode,
            preset,
            dir: var("XTP_STREAMLINE_DIR")
                .filter(|v| !v.trim().is_empty())
                .map_or(default_dir, PathBuf::from),
            jitter: plan::pair(var("XTP_DLSS_JITTER").as_deref()),
            mvec: plan::pair(var("XTP_DLSS_MV").as_deref()),
            reactive: var("XTP_DLSS_REACTIVE").is_none_or(|v| v.trim() != "0"),
            log_dir: var("XTP_STREAMLINE_LOG")
                .filter(|v| !v.trim().is_empty() && v.trim() != "0")
                .map(PathBuf::from),
            hudless: var("XTP_FRAMEGEN_HUDLESS").is_none_or(|v| v.trim() != "0"),
            present_hook: on("XTP_STREAMLINE_PRESENT"),
            fsr_framegen,
            fidelityfx_dir: fsr::dir_from_env(),
        })
    }

    pub fn any(&self) -> bool {
        self.dlss || self.framegen
    }
}

/// Capabilities initialized for this run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Available {
    pub dlss: bool,
    pub framegen: bool,
    pub fsr_framegen: bool,
}

/// One upscaling dispatch passed from HLE (`ffxDispatch`) into `xtp-gpu`.
#[derive(Clone, Copy, Debug)]
pub struct Upscale {
    pub context: usize,
    pub list: This,
    /// Colour, depth, motion vectors, exposure, reactive mask, transparency, output.
    pub resources: [(This, u32); 7],
    pub camera: plan::Camera,
    pub pre_exposure: f32,
    pub frame_ms: f32,
}

// SAFETY: pointers to title D3D12 objects staying alive until list completion.
unsafe impl Send for Upscale {}

pub const COLOUR: usize = 0;
pub const DEPTH: usize = 1;
pub const MOTION: usize = 2;
pub const EXPOSURE: usize = 3;
pub const REACTIVE: usize = 4;
pub const OUTPUT: usize = 6;

/// Outcome of `upscale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// DLSS executed in place of XTP's bilinear pass.
    Dlss,
    /// Inputs noted for frame generation; XTP's bilinear pass still runs.
    Noted,
    /// Inactive or unusable; XTP's bilinear pass runs normally.
    No(&'static str),
}

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

pub(super) struct Library(windows_sys::Win32::Foundation::HMODULE);

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: owns the module handle loaded by `LoadLibraryExW`.
        unsafe { windows_sys::Win32::Foundation::FreeLibrary(self.0) };
    }
}

// SAFETY: Win32 module handle safe across threads once initialized.
unsafe impl Send for Library {}
// SAFETY: Win32 module handle safe across threads once initialized.
unsafe impl Sync for Library {}

struct Sl {
    _library: Library,
    init: abi::SlInit,
    is_feature_supported: abi::SlIsFeatureSupported,
    evaluate_feature: abi::SlEvaluateFeature,
    free_resources: abi::SlFreeResources,
    set_tag_for_frame: abi::SlSetTagForFrame,
    get_feature_requirements: abi::SlGetFeatureRequirements,
    get_feature_version: abi::SlGetFeatureVersion,
    upgrade_interface: abi::SlUpgradeInterface,
    set_constants: abi::SlSetConstants,
    get_native_interface: abi::SlGetNativeInterface,
    get_feature_function: abi::SlGetFeatureFunction,
    get_new_frame_token: abi::SlGetNewFrameToken,
    set_d3d_device: abi::SlSetD3DDevice,
}

static SL: OnceLock<Sl> = OnceLock::new();

struct Plan {
    asked: Asked,
    dlss: bool,
    framegen: bool,
}

static PLAN: OnceLock<Plan> = OnceLock::new();

#[derive(Default)]
struct Functions {
    dlss_optimal: Option<abi::SlDlssGetOptimalSettings>,
    dlss_set_options: Option<abi::SlDlssSetOptions>,
    dlssg_set_options: Option<abi::SlDlssgSetOptions>,
    dlssg_get_state: Option<abi::SlDlssgGetState>,
    reflex_set_options: Option<abi::SlReflexSetOptions>,
    pcl_set_marker: Option<abi::SlPclSetMarker>,
}

static FUNCTIONS: OnceLock<Functions> = OnceLock::new();
static DLSS_READY: AtomicBool = AtomicBool::new(false);
static FG_READY: AtomicBool = AtomicBool::new(false);

struct Proxies {
    _device: ID3D12Device,
    queue: ID3D12CommandQueue,
}

// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Send for Proxies {}
// SAFETY: D3D12 interfaces are free-threaded.
unsafe impl Sync for Proxies {}

static PROXIES: OnceLock<Proxies> = OnceLock::new();
static SWAP_CHAIN_PROXIED: AtomicBool = AtomicBool::new(false);
static HUDLESS_WANTED: AtomicBool = AtomicBool::new(false);

struct OptimalEntry {
    output: [u32; 2],
    mode: u32,
    sizes: Option<[[u32; 2]; 3]>,
}

#[derive(Default)]
struct Calls {
    optimal: Vec<OptimalEntry>,
    last: Option<(u32, [u32; 2], [u32; 2])>,
    framegen_on: bool,
    framegen_times: u32,
    simulating: Option<u32>,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    optimal: Vec::new(),
    last: None,
    framegen_on: false,
    framegen_times: 0,
    simulating: None,
});

fn calls() -> std::sync::MutexGuard<'static, Calls> {
    CALLS.lock().unwrap_or_else(|e| e.into_inner())
}

static EVALUATED: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FORWARDED: AtomicU64 = AtomicU64::new(0);
static FG_ON: AtomicU64 = AtomicU64::new(0);
static FG_OFF: AtomicU64 = AtomicU64::new(0);
static FG_SHOWN: AtomicU64 = AtomicU64::new(0);
static EVALUATED_ALL: AtomicU64 = AtomicU64::new(0);
static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
static OVER_BUDGET_ALL: AtomicU64 = AtomicU64::new(0);

static NGX_FAILED: AtomicU64 = AtomicU64::new(0);
static DLSS_GIVEN_UP: AtomicBool = AtomicBool::new(false);
const NGX_FAILED_ENOUGH: u64 = 90;

fn dlss_failing(failed: u64, evaluated: u64) -> bool {
    failed >= NGX_FAILED_ENOUGH && failed * 10 >= evaluated * 9
}

fn ngx_evaluate_failed(text: &str) {
    let failed = NGX_FAILED.fetch_add(1, Relaxed) + 1;
    if !DLSS_GIVEN_UP.load(Relaxed)
        && dlss_failing(failed, EVALUATED_ALL.load(Relaxed))
        && !DLSS_GIVEN_UP.swap(true, Relaxed)
    {
        tracing::error!(
            failed,
            evaluated = EVALUATED_ALL.load(Relaxed),
            last = text,
            "DLSS: driver refused nearly every evaluation; falling back to bilinear upscaling for this session"
        );
        FG_WANTED.store(0, Relaxed);
    }
}

static FG_STATUS: AtomicU32 = AtomicU32::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// Initializes Streamline and FSR 3 Frame Generation from `XTP_*` environment variables.
pub fn init_from_env() -> Available {
    match Asked::from_env() {
        Ok(asked) => init(&asked),
        Err(why) => {
            tracing::warn!("Streamline: {why}; DLSS and frame generation stay off");
            Available::default()
        }
    }
}

/// Loads Streamline and/or FidelityFX FG if requested. Fails soft cleanly when DLLs are absent.
pub fn init(asked: &Asked) -> Available {
    let available = if !asked.any() {
        Available::default()
    } else {
        match load_and_init(asked) {
            Ok(available) => available,
            Err(why) => {
                tracing::warn!(
                    folder = %asked.dir.display(),
                    "Streamline: {why}; DLSS and frame generation stay off"
                );
                Available::default()
            }
        }
    };
    let fsr_framegen = asked.fsr_framegen && fsr::init(&asked.fidelityfx_dir);
    Available {
        fsr_framegen,
        ..available
    }
}

fn load_and_init(asked: &Asked) -> Result<Available, String> {
    let path = std::path::absolute(asked.dir.join(INTERPOSER)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!(
            "{INTERPOSER} not found in {} (set XTP_STREAMLINE_DIR)",
            asked.dir.display()
        ));
    }
    verify_signature(&path)?;
    let sl = load(&path)?;
    let sl = SL.get_or_init(|| sl);
    let dir_wide: Vec<u16> = wide(&asked.dir);
    let paths = [dir_wide.as_ptr()];
    let log_wide = asked.log_dir.as_deref().map(wide);
    let mut features = Vec::new();
    if asked.dlss {
        features.push(abi::FEATURE_DLSS);
    }
    if asked.framegen {
        features.extend([abi::FEATURE_DLSS_G, abi::FEATURE_REFLEX, abi::FEATURE_PCL]);
    }
    let preferences = abi::Preferences {
        base: abi::BaseStructure::new(abi::PREFERENCES, 1),
        show_console: false,
        log_level: if asked.log_dir.is_some() {
            abi::LOG_VERBOSE
        } else {
            abi::LOG_DEFAULT
        },
        paths_to_plugins: paths.as_ptr(),
        num_paths_to_plugins: 1,
        path_to_logs_and_data: log_wide.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
        allocate_callback: std::ptr::null(),
        release_callback: std::ptr::null(),
        log_message_callback: Some(log_message),
        flags: abi::DISABLE_CL_STATE_TRACKING
            | abi::DISABLE_DEBUG_TEXT
            | abi::USE_MANUAL_HOOKING
            | abi::USE_DXGI_FACTORY_PROXY
            | abi::USE_FRAME_BASED_RESOURCE_TAGGING,
        features_to_load: features.as_ptr(),
        num_features_to_load: features.len() as u32,
        application_id: 0,
        engine: abi::ENGINE_CUSTOM,
        engine_version: ENGINE_VERSION.as_ptr(),
        project_id: PROJECT_ID.as_ptr(),
        render_api: abi::RENDER_API_D3D12,
    };
    // SAFETY: valid preferences struct copied by `slInit`.
    let code = unsafe { (sl.init)(&preferences, abi::SDK_VERSION) };
    if code != 0 {
        return Err(format!(
            "slInit failed: {} ({code})",
            abi::result_name(code)
        ));
    }
    let adapter = default_adapter();
    let luid = adapter.as_ref().map(|a| a.1);
    let supported = |feature: u32| -> Result<(), String> {
        let Some(luid) = luid else {
            return Err("no adapter".into());
        };
        let info = abi::AdapterInfo {
            base: abi::BaseStructure::new(abi::ADAPTER_INFO, 1),
            device_luid: std::ptr::from_ref(&luid).cast(),
            device_luid_size: size_of_val(&luid) as u32,
            vk_physical_device: std::ptr::null_mut(),
        };
        // SAFETY: adapter description living through the call.
        let code = unsafe { (sl.is_feature_supported)(feature, &info) };
        if code == 0 {
            Ok(())
        } else {
            Err(format!("{} ({code})", abi::result_name(code)))
        }
    };
    let dlss = asked.dlss
        && report(
            "DLSS Super Resolution",
            abi::FEATURE_DLSS,
            supported(abi::FEATURE_DLSS),
            sl,
        );
    let framegen = asked.framegen
        && report(
            "DLSS Frame Generation",
            abi::FEATURE_DLSS_G,
            supported(abi::FEATURE_DLSS_G),
            sl,
        )
        && report(
            "Reflex",
            abi::FEATURE_REFLEX,
            supported(abi::FEATURE_REFLEX),
            sl,
        );
    tracing::info!(
        library = %path.display(),
        sdk = "2.14.16",
        adapter = adapter.as_ref().map_or("?", |a| a.0.as_str()),
        dlss,
        framegen,
        mode = asked.mode.name(),
        preset = asked.preset,
        "Streamline initialized"
    );
    let _ = PLAN.set(Plan {
        asked: asked.clone(),
        dlss,
        framegen,
    });
    Ok(Available {
        dlss,
        framegen,
        fsr_framegen: false,
    })
}

fn report(name: &str, feature: u32, supported: Result<(), String>, sl: &Sl) -> bool {
    let mut requirements = unsafe_zeroed_requirements();
    // SAFETY: initialized output structure for `slGetFeatureRequirements`.
    let asked = unsafe { (sl.get_feature_requirements)(feature, &mut requirements) };
    let needs = (asked == 0).then(|| {
        format!(
            "OS {} (needs {}), driver {} (needs {}){}{}",
            requirements.os_version_detected,
            requirements.os_version_required,
            requirements.driver_version_detected,
            requirements.driver_version_required,
            if requirements.flags & abi::REQUIRES_HARDWARE_SCHEDULING != 0 {
                ", hardware GPU scheduling"
            } else {
                ""
            },
            if requirements.flags & abi::REQUIRES_VSYNC_OFF != 0 {
                ", v-sync off"
            } else {
                ""
            },
        )
    });
    match supported {
        Ok(()) => {
            tracing::info!(
                requirements = needs.as_deref().unwrap_or("?"),
                "Streamline: {name} supported"
            );
            true
        }
        Err(why) => {
            tracing::warn!(
                requirements = needs.as_deref().unwrap_or("?"),
                "Streamline: {name} unavailable: {why}"
            );
            false
        }
    }
}

fn unsafe_zeroed_requirements() -> abi::FeatureRequirements {
    // SAFETY: plain C struct; pointers nulled and zero-initialized before setting header.
    let mut r: abi::FeatureRequirements = unsafe { std::mem::zeroed() };
    r.base = abi::BaseStructure::new(abi::FEATURE_REQUIREMENTS, 2);
    r
}

unsafe extern "C" fn log_message(kind: u32, message: *const c_char) {
    if message.is_null() {
        return;
    }
    // SAFETY: Streamline passes a valid NUL-terminated string.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    let text = text.trim_end();
    let noise = text.contains("since it is was not requested by the host");
    match kind {
        abi::LOG_ERROR => {
            tracing::error!(target: "streamline", "{text}");
            if text.contains("NGX evaluate feature failed") {
                ngx_evaluate_failed(text);
            }
        }
        abi::LOG_WARN if !noise => tracing::warn!(target: "streamline", "{text}"),
        _ => tracing::debug!(target: "streamline", "{text}"),
    }
}

pub(super) fn wide(path: &Path) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str().encode_wide().chain([0]).collect()
}

fn default_adapter() -> Option<(String, windows::Win32::Foundation::LUID)> {
    // SAFETY: plain DXGI queries; adapter selected via XTP's adapter order when available.
    unsafe {
        if let Some(unknown) = crate::dxgi::host_adapter()
            && let Ok(adapter) = unknown.cast::<IDXGIAdapter1>()
            && let Ok(desc) = adapter.GetDesc1()
        {
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            return Some((
                String::from_utf16_lossy(&desc.Description[..len]),
                desc.AdapterLuid,
            ));
        }
        let factory: IDXGIFactory1 = CreateDXGIFactory1().ok()?;
        let adapter = factory.EnumAdapters1(0).ok()?;
        let desc = adapter.GetDesc1().ok()?;
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        Some((
            String::from_utf16_lossy(&desc.Description[..len]),
            desc.AdapterLuid,
        ))
    }
}

/// Checks the Authenticode signature of `path` offline using `wintrust.dll`.
pub(super) fn verify_signature(path: &Path) -> Result<(), String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };
    #[repr(C)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }
    #[repr(C)]
    struct WintrustFileInfo {
        cb_struct: u32,
        pcwsz_file_path: *const u16,
        h_file: *mut c_void,
        pg_known_subject: *mut c_void,
    }
    #[repr(C)]
    struct WintrustData {
        cb_struct: u32,
        policy_callback_data: *mut c_void,
        sip_client_data: *mut c_void,
        ui_choice: u32,
        revocation_checks: u32,
        union_choice: u32,
        file_info: *mut WintrustFileInfo,
        state_action: u32,
        state_data: *mut c_void,
        url_reference: *const u16,
        prov_flags: u32,
        ui_context: u32,
        signature_settings: *mut c_void,
    }
    type WinVerifyTrust =
        unsafe extern "system" fn(*mut c_void, *mut Guid, *mut WintrustData) -> i32;

    const WTD_UI_NONE: u32 = 2;
    const WTD_REVOKE_NONE: u32 = 0;
    const WTD_CHOICE_FILE: u32 = 1;
    const WTD_STATEACTION_VERIFY: u32 = 1;
    const WTD_STATEACTION_CLOSE: u32 = 2;
    const WTD_REVOCATION_CHECK_NONE: u32 = 0x0010;
    const WTD_CACHE_ONLY_URL_RETRIEVAL: u32 = 0x1000;

    let dll_name = wide(Path::new("wintrust.dll"));
    // SAFETY: loading system DLL from System32 only.
    let wintrust = unsafe {
        LoadLibraryExW(
            dll_name.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if wintrust.is_null() {
        return Err("wintrust.dll unavailable".into());
    }
    let _guard = Library(wintrust);
    // SAFETY: static export lookup on loaded `wintrust.dll`.
    let proc = unsafe { GetProcAddress(wintrust, c"WinVerifyTrust".as_ptr().cast()) }
        .ok_or_else(|| "wintrust.dll has no WinVerifyTrust".to_owned())?;
    // SAFETY: WinVerifyTrust export signature.
    let verify: WinVerifyTrust = unsafe { std::mem::transmute(proc) };

    let file = wide(path);
    let mut info = WintrustFileInfo {
        cb_struct: size_of::<WintrustFileInfo>() as u32,
        pcwsz_file_path: file.as_ptr(),
        h_file: std::ptr::null_mut(),
        pg_known_subject: std::ptr::null_mut(),
    };
    let mut data = WintrustData {
        cb_struct: size_of::<WintrustData>() as u32,
        policy_callback_data: std::ptr::null_mut(),
        sip_client_data: std::ptr::null_mut(),
        ui_choice: WTD_UI_NONE,
        revocation_checks: WTD_REVOKE_NONE,
        union_choice: WTD_CHOICE_FILE,
        file_info: &mut info,
        state_action: WTD_STATEACTION_VERIFY,
        state_data: std::ptr::null_mut(),
        url_reference: std::ptr::null(),
        prov_flags: WTD_CACHE_ONLY_URL_RETRIEVAL | WTD_REVOCATION_CHECK_NONE,
        ui_context: 0,
        signature_settings: std::ptr::null_mut(),
    };
    let mut action = Guid {
        data1: 0x00aa_c56b,
        data2: 0xcd44,
        data3: 0x11d0,
        data4: [0x8c, 0xc2, 0x00, 0xc0, 0x4f, 0xc2, 0x95, 0xee],
    };
    // SAFETY: valid structs living across verify and close calls.
    let code = unsafe { verify(std::ptr::null_mut(), &mut action, &mut data) };
    data.state_action = WTD_STATEACTION_CLOSE;
    // SAFETY: closes state opened above.
    unsafe { verify(std::ptr::null_mut(), &mut action, &mut data) };
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} has invalid Authenticode signature ({:#x})",
            path.display(),
            code as u32
        ))
    }
}

fn load(path: &Path) -> Result<Sl, String> {
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    let file = wide(path);
    // SAFETY: NUL-terminated full path; searches plugin folder and System32 only.
    let module = unsafe {
        LoadLibraryExW(
            file.as_ptr(),
            std::ptr::null_mut(),
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
    };
    if module.is_null() {
        return Err(format!(
            "{INTERPOSER} did not load ({})",
            std::io::Error::last_os_error()
        ));
    }
    let library = Library(module);
    let find = |name: &CStr| {
        // SAFETY: loaded module handle and static export name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{INTERPOSER} missing export {}", name.to_string_lossy()))
    };
    macro_rules! get {
        ($name:literal, $t:ty) => {
            // SAFETY: signature matches Streamline C API header.
            unsafe { std::mem::transmute::<*const c_void, $t>(find($name)?) }
        };
    }
    Ok(Sl {
        init: get!(c"slInit", abi::SlInit),
        is_feature_supported: get!(c"slIsFeatureSupported", abi::SlIsFeatureSupported),
        evaluate_feature: get!(c"slEvaluateFeature", abi::SlEvaluateFeature),
        free_resources: get!(c"slFreeResources", abi::SlFreeResources),
        set_tag_for_frame: get!(c"slSetTagForFrame", abi::SlSetTagForFrame),
        get_feature_requirements: get!(c"slGetFeatureRequirements", abi::SlGetFeatureRequirements),
        get_feature_version: get!(c"slGetFeatureVersion", abi::SlGetFeatureVersion),
        upgrade_interface: get!(c"slUpgradeInterface", abi::SlUpgradeInterface),
        set_constants: get!(c"slSetConstants", abi::SlSetConstants),
        get_native_interface: get!(c"slGetNativeInterface", abi::SlGetNativeInterface),
        get_feature_function: get!(c"slGetFeatureFunction", abi::SlGetFeatureFunction),
        get_new_frame_token: get!(c"slGetNewFrameToken", abi::SlGetNewFrameToken),
        set_d3d_device: get!(c"slSetD3DDevice", abi::SlSetD3DDevice),
        _library: library,
    })
}

/// Whether FidelityFX dispatches should inspect or substitute via DLSS/FG.
pub fn serving() -> bool {
    PLAN.get().is_some_and(|p| p.dlss || p.framegen) || fsr::noting()
}

/// Hands `device` to Streamline and creates a proxied direct queue if DLSS-G is active.
pub(crate) fn device_made(device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let plan = PLAN.get()?;
    let sl = SL.get()?;
    // SAFETY: live native ID3D12Device.
    let code = unsafe { (sl.set_d3d_device)(device.as_raw()) };
    if code != 0 {
        tracing::warn!(
            "Streamline: slSetD3DDevice failed: {} ({code}); DLSS and frame generation stay off",
            abi::result_name(code)
        );
        return None;
    }
    let function = |feature: u32, name: &CStr| -> Option<*mut c_void> {
        let mut f = std::ptr::null_mut();
        // SAFETY: initialized feature name string and out pointer.
        let code = unsafe { (sl.get_feature_function)(feature, name.as_ptr(), &mut f) };
        if code != 0 || f.is_null() {
            tracing::warn!(
                "Streamline: missing {} ({}, {code})",
                name.to_string_lossy(),
                abi::result_name(code)
            );
            return None;
        }
        Some(f)
    };
    macro_rules! f {
        ($feature:expr, $name:literal, $t:ty) => {
            // SAFETY: signature matches Streamline feature API.
            function($feature, $name).map(|f| unsafe { std::mem::transmute::<*mut c_void, $t>(f) })
        };
    }
    let mut functions = Functions::default();
    if plan.dlss {
        functions.dlss_optimal = f!(
            abi::FEATURE_DLSS,
            c"slDLSSGetOptimalSettings",
            abi::SlDlssGetOptimalSettings
        );
        functions.dlss_set_options = f!(
            abi::FEATURE_DLSS,
            c"slDLSSSetOptions",
            abi::SlDlssSetOptions
        );
        let ready = functions.dlss_optimal.is_some() && functions.dlss_set_options.is_some();
        log_version(sl, abi::FEATURE_DLSS, "DLSS Super Resolution");
        DLSS_READY.store(ready, Release);
    }
    let mut queue = None;
    if plan.framegen {
        functions.dlssg_set_options = f!(
            abi::FEATURE_DLSS_G,
            c"slDLSSGSetOptions",
            abi::SlDlssgSetOptions
        );
        functions.dlssg_get_state = f!(
            abi::FEATURE_DLSS_G,
            c"slDLSSGGetState",
            abi::SlDlssgGetState
        );
        functions.reflex_set_options = f!(
            abi::FEATURE_REFLEX,
            c"slReflexSetOptions",
            abi::SlReflexSetOptions
        );
        functions.pcl_set_marker = f!(abi::FEATURE_PCL, c"slPCLSetMarker", abi::SlPclSetMarker);
        log_version(sl, abi::FEATURE_DLSS_G, "DLSS Frame Generation");
        log_version(sl, abi::FEATURE_REFLEX, "Reflex");
        let have = functions.dlssg_set_options.is_some()
            && functions.dlssg_get_state.is_some()
            && functions.reflex_set_options.is_some()
            && functions.pcl_set_marker.is_some();
        if have {
            if let Some(reflex) = functions.reflex_set_options {
                let options = abi::ReflexOptions {
                    base: abi::BaseStructure::new(abi::REFLEX_OPTIONS, 1),
                    mode: abi::REFLEX_LOW_LATENCY,
                    frame_limit_us: 0,
                    use_markers_to_optimize: false,
                    virtual_key: 0,
                    id_thread: 0,
                };
                // SAFETY: valid Reflex options struct.
                let code = unsafe { reflex(&options) };
                tracing::info!(
                    code,
                    result = abi::result_name(code),
                    "Streamline: Reflex low latency enabled"
                );
            }
            queue = proxied_queue(sl, device);
        }
        FG_READY.store(have && queue.is_some(), Release);
        if !(have && queue.is_some()) {
            tracing::warn!("DLSS Frame Generation disabled: Streamline queue handover failed");
        }
    }
    let _ = FUNCTIONS.set(functions);
    queue
}

fn log_version(sl: &Sl, feature: u32, name: &str) {
    let mut version = abi::FeatureVersion {
        base: abi::BaseStructure::new(abi::FEATURE_VERSION, 1),
        version_sl: abi::Version::default(),
        version_ngx: abi::Version::default(),
    };
    // SAFETY: valid FeatureVersion output pointer.
    let code = unsafe { (sl.get_feature_version)(feature, &mut version) };
    if code == 0 {
        tracing::info!(
            streamline = %version.version_sl,
            ngx = %version.version_ngx,
            "Streamline: {name} loaded"
        );
    } else {
        tracing::warn!(
            "Streamline: {name} version query failed: {} ({code})",
            abi::result_name(code)
        );
    }
}

fn proxied_queue(sl: &Sl, device: &ID3D12Device) -> Option<ID3D12CommandQueue> {
    let mut raw = device.as_raw();
    // SAFETY: upgrades device pointer into a Streamline proxy retaining its own refcount.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == device.as_raw() {
        tracing::warn!(
            "Streamline: device upgrade failed: {} ({code})",
            abi::result_name(code)
        );
        return None;
    }
    // SAFETY: proxy reference returned by `slUpgradeInterface`.
    let proxy_device = unsafe { ID3D12Device::from_raw(raw) };
    let desc = D3D12_COMMAND_QUEUE_DESC {
        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    // SAFETY: plain direct command queue creation through proxy device.
    let proxy_queue: ID3D12CommandQueue = match unsafe { proxy_device.CreateCommandQueue(&desc) } {
        Ok(q) => q,
        Err(e) => {
            tracing::warn!(error = %e, "Streamline: proxy queue creation failed");
            return None;
        }
    };
    let mut native = std::ptr::null_mut();
    // SAFETY: retrieves underlying native queue from Streamline proxy.
    let code = unsafe { (sl.get_native_interface)(proxy_queue.as_raw(), &mut native) };
    if code != 0 || native.is_null() {
        tracing::warn!(
            "Streamline: failed to retrieve native queue: {} ({code})",
            abi::result_name(code)
        );
        return None;
    }
    // SAFETY: native reference acquired by `slGetNativeInterface`.
    let native = unsafe { ID3D12CommandQueue::from_raw(native) };
    let _ = PROXIES.set(Proxies {
        _device: proxy_device,
        queue: proxy_queue,
    });
    Some(native)
}

/// Returns Streamline's DXGI factory + queue proxies when DLSS Frame Generation is active.
pub(crate) fn swap_chain_factory(
    factory: &IDXGIFactory2,
) -> Option<(IDXGIFactory2, ID3D12CommandQueue)> {
    if !FG_READY.load(Acquire) {
        return None;
    }
    let sl = SL.get()?;
    let queue = PROXIES.get()?.queue.clone();
    let mut raw = factory.as_raw();
    // SAFETY: upgrades factory pointer into Streamline DXGI factory proxy.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == factory.as_raw() {
        tracing::warn!(
            "Streamline: DXGI factory upgrade failed: {} ({code})",
            abi::result_name(code)
        );
        FG_READY.store(false, Release);
        return None;
    }
    // SAFETY: proxy reference acquired by `slUpgradeInterface`.
    let proxy = unsafe { IDXGIFactory2::from_raw(raw) };
    Some((proxy, queue))
}

pub(crate) fn swap_chain_made(proxied: bool, error: Option<&windows::core::Error>) {
    SWAP_CHAIN_PROXIED.store(proxied, Release);
    HUDLESS_WANTED.store(
        proxied && FG_READY.load(Acquire) && PLAN.get().is_some_and(|p| p.asked.hudless),
        Release,
    );
    if proxied {
        tracing::info!("Streamline: swap chain proxied for DLSS Frame Generation");
    } else {
        FG_READY.store(false, Release);
        tracing::warn!(
            error = error.map(|e| e.to_string()).unwrap_or_default(),
            "Streamline: swap chain proxy creation failed; DLSS Frame Generation disabled"
        );
    }
}

/// `XTP_STREAMLINE_PRESENT=1` swap chain upgrade when DLSS SR runs without FG.
pub(crate) fn present_hooked(swap_chain: IDXGISwapChain3) -> IDXGISwapChain3 {
    let (Some(plan), Some(sl)) = (PLAN.get(), SL.get()) else {
        return swap_chain;
    };
    if !plan.asked.present_hook
        || !plan.dlss
        || !DLSS_READY.load(Acquire)
        || SWAP_CHAIN_PROXIED.load(Acquire)
    {
        return swap_chain;
    }
    let mut raw = swap_chain.as_raw();
    // SAFETY: upgrades swap chain to observe Present calls.
    let code = unsafe { (sl.upgrade_interface)(&mut raw) };
    if code != 0 || raw.is_null() || raw == swap_chain.as_raw() {
        return swap_chain;
    }
    // SAFETY: upgraded swap chain proxy reference.
    unsafe { IDXGISwapChain3::from_raw(raw) }
}

fn frame_token(sl: &Sl, index: u32) -> Option<*mut abi::FrameToken> {
    let mut token = std::ptr::null_mut();
    // SAFETY: out pointer and frame index.
    let code = unsafe { (sl.get_new_frame_token)(&mut token, &index) };
    (code == 0 && !token.is_null()).then_some(token)
}

/// Evaluates DLSS and/or notes depth/motion vectors for Frame Generation into `host`.
pub(crate) fn upscale(host: &crate::host::HostList, up: &Upscale) -> Taken {
    if DLSS_GIVEN_UP.load(Relaxed) {
        return Taken::No("DLSS disabled for session after repeated evaluation errors");
    }
    let plan = PLAN.get();
    let dlss = plan.is_some_and(|p| p.dlss) && DLSS_READY.load(Acquire);
    let framegen = plan.is_some_and(|p| p.framegen) && FG_READY.load(Acquire) || fsr::noting();
    if !dlss && !framegen {
        return Taken::No("Streamline and FSR 3 FG inactive");
    }
    if [COLOUR, DEPTH, MOTION, OUTPUT]
        .iter()
        .any(|&i| up.resources[i].0.is_null())
    {
        return Taken::No("missing required texture");
    }
    if up.camera.render.contains(&0) || up.camera.output.contains(&0) {
        return Taken::No("empty dimensions");
    }
    if dlss && let Err(why) = validate(up) {
        return Taken::No(why);
    }
    let id = NEXT_ID.fetch_add(1, Relaxed) + 1;
    if framegen {
        note(host, up, id);
    }
    if dlss && evaluate(host, up, id) {
        Taken::Dlss
    } else if framegen {
        if dlss {
            FORWARDED.fetch_add(1, Relaxed);
        }
        Taken::Noted
    } else {
        FORWARDED.fetch_add(1, Relaxed);
        Taken::No("DLSS evaluation skipped")
    }
}

fn validate(up: &Upscale) -> Result<(), &'static str> {
    for (i, &(resource, state)) in up.resources.iter().enumerate() {
        if resource.is_null() || i == 5 {
            continue;
        }
        if !crate::resource::is_resource(resource) {
            return Err("upscale input is not a D3D12 resource");
        }
        let Some(copy) = crate::resource::host_copy(resource) else {
            return Err("upscale input has no host texture");
        };
        let wanted = if i == OUTPUT {
            plan::output_state(state)
        } else {
            plan::input_state(state)
        };
        if crate::host::legal_state(&copy.texture, wanted) != wanted {
            return Err("upscale texture state disallowed on host");
        }
    }
    Ok(())
}

fn host_texture(
    list: &crate::host::HostList,
    resource: This,
    state: u32,
) -> Option<(ID3D12Resource, u32)> {
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(list, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

fn prepare_input(list: &crate::host::HostList, resource: This) -> Option<()> {
    let texture = crate::resource::host_resource(resource)?;
    if !crate::resource::alias_copy(list, resource) && crate::texture::title_written(texture) {
        crate::texture::upload(list, resource, texture);
    }
    list.twin_use(resource, false, false);
    Some(())
}

fn note(host: &crate::host::HostList, up: &Upscale, id: u64) {
    let (Some(depth), Some(motion)) = (
        crate::resource::host_copy(up.resources[DEPTH].0),
        crate::resource::host_copy(up.resources[MOTION].0),
    ) else {
        return;
    };
    let mut pending = lock(&PENDING);
    pending.retain(|n| id.saturating_sub(n.id) < 16);
    pending.push(Noted {
        id,
        depth,
        motion,
        camera: up.camera,
        frame_ms: up.frame_ms,
    });
    drop(pending);
    host.mark_upscale(id);
}

struct Noted {
    id: u64,
    depth: Arc<crate::resource::HostTexture>,
    motion: Arc<crate::resource::HostTexture>,
    camera: plan::Camera,
    frame_ms: f32,
}

// SAFETY: `HostTexture` contains free-threaded D3D12 interfaces and atomics.
unsafe impl Send for Noted {}

pub(crate) struct Inputs {
    pub(crate) depth: (ID3D12Resource, u32),
    pub(crate) motion: (ID3D12Resource, u32),
    pub(crate) camera: plan::Camera,
    pub(crate) frame_ms: f32,
}

static PENDING: Mutex<Vec<Noted>> = Mutex::new(Vec::new());
static SUBMITTED: Mutex<Option<Noted>> = Mutex::new(None);
static PRESENTED_ID: AtomicU64 = AtomicU64::new(0);

/// Promotes the upscaling recorded in a submitted host list as latest for the upcoming present.
pub(crate) fn submitted(id: u64) {
    let noted = {
        let mut pending = lock(&PENDING);
        pending
            .iter()
            .position(|n| n.id == id)
            .map(|i| pending.swap_remove(i))
    };
    if let Some(noted) = noted {
        let mut latest = lock(&SUBMITTED);
        if latest.as_ref().is_none_or(|l| l.id < noted.id) {
            *latest = Some(noted);
        }
    }
}

pub(crate) fn fresh_inputs() -> Option<Inputs> {
    let latest = lock(&SUBMITTED);
    let n = latest
        .as_ref()
        .filter(|n| n.id > PRESENTED_ID.load(Relaxed))?;
    PRESENTED_ID.store(n.id, Relaxed);
    Some(Inputs {
        depth: (n.depth.texture.clone(), n.depth.state.load(Relaxed)),
        motion: (n.motion.texture.clone(), n.motion.state.load(Relaxed)),
        camera: n.camera,
        frame_ms: n.frame_ms,
    })
}

fn evaluate(host: &crate::host::HostList, up: &Upscale, id: u64) -> bool {
    let Some(plan) = PLAN.get() else {
        return false;
    };
    let camera = up.camera;
    let fail = |why: &str| {
        FAILED.fetch_add(1, Relaxed);
        tracing::warn!(id, "DLSS evaluation skipped: {why}");
        false
    };
    let used = |i: usize| {
        !up.resources[i].0.is_null()
            && (i != REACTIVE || plan.asked.reactive)
            && (i != EXPOSURE || camera.flags & plan::FFX_AUTO_EXPOSURE == 0)
    };
    let mut textures: Textures = Default::default();
    for i in [COLOUR, DEPTH, MOTION, EXPOSURE, REACTIVE, OUTPUT] {
        if !used(i) {
            continue;
        }
        let (resource, state) = up.resources[i];
        if i != OUTPUT && prepare_input(host, resource).is_none() {
            return fail("input texture could not be prepared");
        }
        let wanted = if i == OUTPUT {
            plan::output_state(state)
        } else {
            plan::input_state(state)
        };
        let Some((texture, legal)) = host_texture(host, resource, wanted) else {
            return fail("missing host texture");
        };
        if legal != wanted {
            return fail("unsupported host state");
        }
        textures[i] = Some((texture, legal));
    }
    let recorded = match record(host.list.as_raw(), &textures, &camera, up.pre_exposure, id) {
        Ok(recorded) => recorded,
        Err(why) => return fail(&why),
    };
    let output = up.resources[OUTPUT].0;
    crate::resource::decode::wrote(host, output);
    crate::texture::gpu_write(host, output, false);
    for (tex, _) in textures.iter().flatten() {
        host.keep(tex);
    }
    EVALUATED.fetch_add(1, Relaxed);
    let all = EVALUATED_ALL.fetch_add(1, Relaxed) + 1;
    if recorded.over_budget {
        OVER_BUDGET.fetch_add(1, Relaxed);
        if OVER_BUDGET_ALL.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                id,
                "DLSS recorded over VRAM budget (warning: out of VRAM, 39)"
            );
        }
    }
    if all == 1 || recorded.changed {
        tracing::info!(
            render = ?camera.render,
            output = ?camera.output,
            mode = plan::sl_mode_name(recorded.mode),
            asked = plan.asked.mode.name(),
            preset = plan.asked.preset,
            optimal = ?recorded.optimal,
            evaluations = all,
            "DLSS: upscaling active"
        );
    }
    true
}

type Textures = [Option<(ID3D12Resource, u32)>; 7];

struct Recorded {
    mode: u32,
    optimal: Option<[u32; 2]>,
    changed: bool,
    over_budget: bool,
}

const OUT_OF_VRAM: i32 = 39;

fn evaluated(code: i32) -> Option<bool> {
    match code {
        0 => Some(false),
        OUT_OF_VRAM => Some(true),
        _ => None,
    }
}

fn record(
    list: *mut c_void,
    textures: &Textures,
    camera: &plan::Camera,
    pre_exposure: f32,
    id: u64,
) -> Result<Recorded, String> {
    let (Some(plan), Some(sl), Some(functions)) = (PLAN.get(), SL.get(), FUNCTIONS.get()) else {
        return Err("Streamline is not ready".into());
    };
    let (Some(optimal_of), Some(set_options)) =
        (functions.dlss_optimal, functions.dlss_set_options)
    else {
        return Err("missing DLSS feature functions".into());
    };
    let mut calls = calls();
    let output = camera.output;
    let answered = |calls: &mut Calls, mode: u32| -> Option<[[u32; 2]; 3]> {
        if let Some(entry) = calls
            .optimal
            .iter()
            .find(|e| e.output == output && e.mode == mode)
        {
            return entry.sizes;
        }
        let options = abi::DlssOptions::new(mode, output, plan.asked.preset);
        let mut settings = abi::DlssOptimalSettings::default();
        // SAFETY: filled options and out struct for `slDLSSGetOptimalSettings`.
        let code = unsafe { optimal_of(&options, &mut settings) };
        let sizes = (code == 0 && settings.optimal_render_width > 0).then_some([
            [
                settings.optimal_render_width,
                settings.optimal_render_height,
            ],
            [settings.render_width_min, settings.render_height_min],
            [settings.render_width_max, settings.render_height_max],
        ]);
        calls.optimal.push(OptimalEntry {
            output,
            mode,
            sizes,
        });
        sizes
    };
    let range = std::env::var_os("XTP_DLSS_RANGE").is_none_or(|v| v != "0");
    let render = camera.render;
    let optimal = |calls: &mut Calls, mode: u32| -> Option<[u32; 2]> {
        let [opt, min, max] = answered(calls, mode)?;
        let smaller = opt[0] < render[0] || opt[1] < render[1];
        let held = min[0] <= render[0]
            && min[1] <= render[1]
            && max[0] >= render[0]
            && max[1] >= render[1];
        if range && smaller && held {
            return Some(max);
        }
        Some(opt)
    };
    let sizes: Vec<(u32, Option<[u32; 2]>)> = plan::MODES
        .iter()
        .map(|&m| (m, optimal(&mut calls, m)))
        .collect();
    let optimal_of_mode = |m: u32| sizes.iter().find(|s| s.0 == m).and_then(|s| s.1);
    let Some(mode) = plan::pick_mode(camera.render, output, optimal_of_mode) else {
        if let Some(fixed) = plan::one_size_for_all(&sizes) {
            once!(
                warn,
                "DLSS answers {fixed:?} for all modes, rejecting render size {:?}; disable driver DLSS overrides",
                camera.render
            );
        }
        return Err(format!(
            "no DLSS mode fits render {:?} -> output {output:?}",
            camera.render
        ));
    };
    let mut options = abi::DlssOptions::new(mode, output, plan.asked.preset);
    options.pre_exposure = if pre_exposure > 0.0 {
        pre_exposure
    } else {
        1.0
    };
    options.color_buffers_hdr = abi::boolean(camera.flags & plan::FFX_HIGH_DYNAMIC_RANGE != 0);
    options.use_auto_exposure = abi::boolean(textures[EXPOSURE].is_none());
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    // SAFETY: valid viewport handle and options.
    let code = unsafe { set_options(&viewport, &options) };
    if code != 0 {
        return Err(format!(
            "slDLSSSetOptions: {} ({code})",
            abi::result_name(code)
        ));
    }
    let changed = calls.last != Some((mode, camera.render, output));
    calls.last = Some((mode, camera.render, output));
    let token = frame_token(sl, id as u32).ok_or("no frame token")?;
    let constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
    // SAFETY: valid constants, token, and viewport.
    let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
    if code != 0 {
        return Err(format!(
            "slSetConstants: {} ({code})",
            abi::result_name(code)
        ));
    }
    let kinds = [
        (COLOUR, abi::BUFFER_SCALING_INPUT_COLOR, camera.render),
        (DEPTH, abi::BUFFER_DEPTH, camera.render),
        (MOTION, abi::BUFFER_MOTION_VECTORS, camera.motion_size()),
        (EXPOSURE, abi::BUFFER_EXPOSURE, [1, 1]),
        (REACTIVE, abi::BUFFER_BIAS_CURRENT_COLOR_HINT, camera.render),
        (OUTPUT, abi::BUFFER_SCALING_OUTPUT_COLOR, output),
    ];
    let mut resources: Vec<(abi::Resource, u32, [u32; 2])> = kinds
        .iter()
        .filter_map(|&(i, kind, size)| {
            textures[i]
                .as_ref()
                .map(|(t, state)| (abi::Resource::texture(t.as_raw(), *state), kind, size))
        })
        .collect();
    let mut tags: Vec<abi::ResourceTag> = resources
        .iter_mut()
        .map(|(r, kind, size)| {
            abi::ResourceTag::new(
                r,
                *kind,
                abi::VALID_UNTIL_EVALUATE,
                abi::Extent::sized(*size),
            )
        })
        .collect();
    let mut inputs: Vec<*const abi::BaseStructure> = vec![std::ptr::from_ref(&viewport.base)];
    inputs.extend(tags.iter_mut().map(|t| std::ptr::from_ref(&t.base)));
    // SAFETY: open D3D12 command list and live tagged resources through `slEvaluateFeature`.
    let code = unsafe {
        (sl.evaluate_feature)(
            abi::FEATURE_DLSS,
            token,
            inputs.as_ptr(),
            inputs.len() as u32,
            list,
        )
    };
    let Some(over_budget) = evaluated(code) else {
        return Err(format!(
            "slEvaluateFeature: {} ({code})",
            abi::result_name(code)
        ));
    };
    Ok(Recorded {
        mode,
        optimal: optimal_of_mode(mode),
        changed,
        over_budget,
    })
}

/// Frees Streamline resources after GPU work retires when a FidelityFX context is destroyed.
pub fn upscaler_destroyed(context: usize) {
    let _ = context;
    let (Some(sl), true) = (SL.get(), DLSS_READY.load(Acquire)) else {
        return;
    };
    if let Some(host) = crate::host::made() {
        host.drain();
    }
    let viewport = abi::ViewportHandle::new(VIEWPORT_DLSS);
    let mut calls = calls();
    // SAFETY: drained GPU ensures no in-flight commands reference freed DLSS resources.
    let code = unsafe { (sl.free_resources)(abi::FEATURE_DLSS, &viewport) };
    calls.last = None;
    tracing::info!(
        code,
        result = abi::result_name(code),
        "DLSS resources released"
    );
}

static SHOWN: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
static SHOWN_NEXT: AtomicU32 = AtomicU32::new(0);
static HUD_SUBMITTED: Mutex<Vec<Copied>> = Mutex::new(Vec::new());

struct Copied {
    target: usize,
    texture: ID3D12Resource,
}

// SAFETY: D3D12 resource is free-threaded.
unsafe impl Send for Copied {}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

fn hudless_wanted() -> bool {
    HUDLESS_WANTED.load(Relaxed)
}

fn hudless_for(shown: &ID3D12Resource) -> Option<ID3D12Resource> {
    let shown = shown.as_raw() as usize;
    if !SHOWN.iter().any(|s| s.load(Relaxed) == shown) {
        SHOWN[SHOWN_NEXT.fetch_add(1, Relaxed) as usize % SHOWN.len()].store(shown, Relaxed);
    }
    let mut submitted = lock(&HUD_SUBMITTED);
    let first = submitted
        .iter()
        .position(|c| c.target == shown)
        .map(|i| submitted.remove(i));
    submitted.retain(|c| c.target != shown);
    first.map(|c| c.texture)
}

pub(crate) struct Planes<'a> {
    pub base: (&'a ID3D12Resource, u32),
    pub overlay: Option<(&'a ID3D12Resource, u32)>,
    pub size: [u32; 2],
}

pub(crate) struct Presenting {
    token: *mut abi::FrameToken,
    frame: u32,
}

/// Records Streamline latency markers, camera constants, and DLSS-G options before `Present`.
pub(crate) fn present_begins(frame: u64, planes: Planes<'_>) -> Option<Presenting> {
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) {
        return None;
    }
    let hudless = if planes.overlay.is_none() && hudless_wanted() {
        hudless_for(planes.base.0)
    } else {
        None
    };
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else {
        return None;
    };
    let (Some(set_options), Some(marker)) = (functions.dlssg_set_options, functions.pcl_set_marker)
    else {
        return None;
    };
    let frame = frame as u32;
    let token = frame_token(sl, frame)?;
    let mark = |m: u32| {
        // SAFETY: valid token and PCL marker id.
        unsafe { marker(m, token) };
    };
    let mut calls = calls();
    if calls.simulating != Some(frame) {
        mark(abi::SIMULATION_START);
    }
    calls.simulating = None;
    mark(abi::SIMULATION_END);
    mark(abi::RENDER_SUBMIT_START);
    mark(abi::RENDER_SUBMIT_END);
    let fresh = {
        let latest = lock(&SUBMITTED);
        latest
            .as_ref()
            .filter(|n| n.id > PRESENTED_ID.load(Relaxed))
            .map(|n| {
                (
                    n.id,
                    (n.depth.texture.clone(), n.depth.state.load(Relaxed)),
                    (n.motion.texture.clone(), n.motion.state.load(Relaxed)),
                    n.camera,
                )
            })
    };
    let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
    let on = if let Some((id, (depth, d_state), (motion, m_state), camera)) = fresh {
        PRESENTED_ID.store(id, Relaxed);
        let plan = PLAN.get()?;
        let camera = camera.planes_in_order();
        let constants = camera.constants(plan.asked.jitter, plan.asked.mvec);
        // SAFETY: valid constants, token, and viewport handle.
        let code = unsafe { (sl.set_constants)(&constants, token, &viewport) };
        if code != 0 {
            once!(
                warn,
                "frame generation: slSetConstants: {} ({code})",
                abi::result_name(code)
            );
        }
        let mut resources = vec![
            (
                abi::Resource::texture(depth.as_raw(), d_state),
                abi::BUFFER_DEPTH,
                camera.render,
            ),
            (
                abi::Resource::texture(motion.as_raw(), m_state),
                abi::BUFFER_MOTION_VECTORS,
                camera.motion_size(),
            ),
        ];
        if let Some((over, over_state)) = planes.overlay {
            resources.push((
                abi::Resource::texture(planes.base.0.as_raw(), planes.base.1),
                abi::BUFFER_HUDLESS_COLOR,
                planes.size,
            ));
            resources.push((
                abi::Resource::texture(over.as_raw(), over_state),
                abi::BUFFER_UI_COLOR_AND_ALPHA,
                planes.size,
            ));
        } else if let Some(copy) = &hudless {
            resources.push((
                abi::Resource::texture(copy.as_raw(), D3D12_RESOURCE_STATE_COPY_DEST.0 as u32),
                abi::BUFFER_HUDLESS_COLOR,
                planes.size,
            ));
        }
        let tags: Vec<abi::ResourceTag> = resources
            .iter_mut()
            .map(|(r, kind, size)| {
                abi::ResourceTag::new(
                    r,
                    *kind,
                    abi::VALID_UNTIL_PRESENT,
                    abi::Extent::sized(*size),
                )
            })
            .collect();
        // SAFETY: valid resource tags living until `Present` consumes them.
        let code = unsafe {
            (sl.set_tag_for_frame)(
                token,
                &viewport,
                tags.as_ptr(),
                tags.len() as u32,
                std::ptr::null_mut(),
            )
        };
        if code != 0 {
            once!(
                warn,
                "frame generation: slSetTagForFrame: {} ({code})",
                abi::result_name(code)
            );
        }
        code == 0
    } else {
        if calls.framegen_on {
            let tags = [
                abi::BUFFER_DEPTH,
                abi::BUFFER_MOTION_VECTORS,
                abi::BUFFER_HUDLESS_COLOR,
                abi::BUFFER_UI_COLOR_AND_ALPHA,
            ]
            .map(|kind| {
                abi::ResourceTag::new(
                    std::ptr::null_mut(),
                    kind,
                    abi::VALID_UNTIL_PRESENT,
                    abi::Extent::default(),
                )
            });
            // SAFETY: null resource tags clearing stale frame-gen bindings.
            unsafe {
                (sl.set_tag_for_frame)(
                    token,
                    &viewport,
                    tags.as_ptr(),
                    tags.len() as u32,
                    std::ptr::null_mut(),
                )
            };
        }
        false
    };
    let wanted = framegen_wanted();
    let on = on && wanted != 0;
    let times = if on { wanted } else { 0 };
    if on != calls.framegen_on || times != calls.framegen_times {
        let mut options = abi::DlssgOptions::new(if on { abi::DLSSG_ON } else { abi::DLSSG_OFF });
        let mut generated = wanted.max(2) - 1;
        if generated > 1
            && let Some(get_state) = functions.dlssg_get_state
        {
            let mut state = abi::DlssgState::default();
            // SAFETY: output `DlssgState` query without options.
            let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
            let most = if code == 0 {
                state.num_frames_to_generate_max.max(1)
            } else {
                1
            };
            if generated > most {
                tracing::warn!(
                    asked = generated + 1,
                    given = most + 1,
                    "DLSS Frame Generation: requested multiplier exceeds GPU limit; clamping"
                );
                generated = most;
            }
        }
        options.num_frames_to_generate = generated;
        options.flags = abi::DLSSG_RETAIN_RESOURCES_WHEN_OFF;
        options.num_back_buffers = 2;
        options.color_width = planes.size[0];
        options.color_height = planes.size[1];
        options.on_error_callback = Some(present_error);
        // SAFETY: valid DLSS-G options on presenting thread.
        let code = unsafe { set_options(&viewport, &options) };
        tracing::info!(
            frame,
            on,
            times = generated + 1,
            code,
            result = abi::result_name(code),
            "DLSS Frame Generation switched"
        );
        if code == 0 || code == OUT_OF_VRAM {
            calls.framegen_on = on;
            calls.framegen_times = times;
        }
    }
    if calls.framegen_on {
        FG_ON.fetch_add(1, Relaxed);
    } else {
        FG_OFF.fetch_add(1, Relaxed);
    }
    drop(calls);
    mark(abi::PRESENT_START);
    Some(Presenting { token, frame })
}

unsafe extern "C" fn present_error(error: *const i32) {
    // SAFETY: Streamline passes an error code by reference for the callback.
    let code = unsafe { error.as_ref() }.copied().unwrap_or(0);
    once!(
        warn,
        hresult = format_args!("{:#x}", code as u32),
        "DLSS Frame Generation: present reported an error"
    );
}

fn framegen_times() -> u32 {
    static TIMES: OnceLock<u32> = OnceLock::new();
    *TIMES.get_or_init(|| {
        std::env::var("XTP_FRAMEGEN_X")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(2, |n| if n == 0 { 0 } else { n.clamp(2, 6) })
    })
}

static FG_WANTED: AtomicU32 = AtomicU32::new(u32::MAX);

fn framegen_wanted() -> u32 {
    match FG_WANTED.load(Relaxed) {
        u32::MAX => framegen_times(),
        n => n,
    }
}

pub(crate) fn present_ends(presenting: Option<Presenting>) {
    let Some(Presenting { token, frame }) = presenting else {
        return;
    };
    let (Some(sl), Some(functions)) = (SL.get(), FUNCTIONS.get()) else {
        return;
    };
    let (Some(marker), Some(get_state)) = (functions.pcl_set_marker, functions.dlssg_get_state)
    else {
        return;
    };
    // SAFETY: end marker for the current frame token.
    unsafe { marker(abi::PRESENT_END, token) };
    let mut calls = calls();
    if let Some(next) = frame_token(sl, frame.wrapping_add(1)) {
        // SAFETY: start marker for the next simulation frame.
        unsafe { marker(abi::SIMULATION_START, next) };
        calls.simulating = Some(frame.wrapping_add(1));
    }
    if calls.framegen_on {
        let mut state = abi::DlssgState::default();
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: fills `DlssgState` for active viewport.
        let code = unsafe { get_state(&viewport, &mut state, std::ptr::null()) };
        if code == 0 {
            FG_SHOWN.fetch_add(u64::from(state.num_frames_actually_presented), Relaxed);
            let before = FG_STATUS.swap(state.status, Relaxed);
            if state.status != before {
                tracing::warn!(
                    status = format_args!("{:#x}", state.status),
                    "DLSS Frame Generation status changed"
                );
            }
        }
    }
}

/// Disables DLSS-G cleanly before swap chain `ResizeBuffers`.
pub(crate) fn resizing() {
    if !FG_READY.load(Acquire) || !SWAP_CHAIN_PROXIED.load(Acquire) {
        return;
    }
    let Some(set_options) = FUNCTIONS.get().and_then(|f| f.dlssg_set_options) else {
        return;
    };
    let mut calls = calls();
    if calls.framegen_on {
        let options = abi::DlssgOptions::new(abi::DLSSG_OFF);
        let viewport = abi::ViewportHandle::new(VIEWPORT_FG);
        // SAFETY: valid DLSS-G off options on presenting thread.
        unsafe { set_options(&viewport, &options) };
        calls.framegen_on = false;
        calls.framegen_times = 0;
    }
}

/// Logs DLSS / FSR 3 Frame Generation stats on the periodic frame-rate line.
pub(crate) fn line(frames: f64) {
    if let Some((on, off, failed, hudless)) = fsr::line_counts()
        && on + off > 0
    {
        tracing::info!(
            "FSR 3 frame generation: {on} presents on ({hudless} hudless), {off} off, {failed} prepare failed"
        );
    }
    let Some(plan) = PLAN.get() else { return };
    let [done, failed, forwarded, on, off, shown, over_budget] = [
        &EVALUATED,
        &FAILED,
        &FORWARDED,
        &FG_ON,
        &FG_OFF,
        &FG_SHOWN,
        &OVER_BUDGET,
    ]
    .map(|c| c.swap(0, Relaxed));
    if plan.dlss || forwarded > 0 {
        tracing::info!(
            "DLSS per frame: {:.2} upscaled, {:.2} failed, {:.2} forwarded ({} total, {} over VRAM budget)",
            done as f64 / frames,
            failed as f64 / frames,
            forwarded as f64 / frames,
            EVALUATED_ALL.load(Relaxed),
            over_budget
        );
    }
    if plan.framegen {
        tracing::info!(
            "DLSS Frame Generation: {on} presents on, {off} off, {shown} frames generated (status {:#x}){}",
            FG_STATUS.load(Relaxed),
            if FG_READY.load(Acquire) && SWAP_CHAIN_PROXIED.load(Acquire) {
                ""
            } else {
                " (inactive)"
            }
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlss_is_given_up_only_when_nearly_every_upscaling_fails() {
        assert!(dlss_failing(599, 600));
        assert!(dlss_failing(90, 100));
        assert!(!dlss_failing(89, 89));
        assert!(!dlss_failing(120, 1000));
        assert!(!dlss_failing(500, 600));
    }

    #[test]
    fn outcome_codes_recognize_out_of_vram_warning() {
        assert_eq!(evaluated(0), Some(false));
        assert_eq!(evaluated(OUT_OF_VRAM), Some(true));
        for code in [15, 20, 25] {
            assert_eq!(evaluated(code), None);
        }
    }
}
