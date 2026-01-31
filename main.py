import os
import platform
import threading
import time
import queue
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import psutil
import customtkinter as ctk
from dotenv import load_dotenv

# google-genai (SDK nueva)
from google import genai

# =========================
# Configuración
# =========================

MODEL_ID = "gemini-2.5-flash"
APP_TITLE = "Sentinel-IA Desktop"

# Intervalos de actualización de la UI (ms)
DASHBOARD_REFRESH_MS = 2000
QUEUE_POLL_MS = 120

# =========================
# Instrucciones del sistema (por agente)
# =========================

SENTINEL_SYSTEM_INSTRUCTIONS = (
    "Eres un experto en análisis de malware. "
    "Tu tarea es revisar listas de procesos de Windows/Linux y detectar posibles anomalías: "
    "nombres sospechosos (typosquatting de procesos del sistema), rutas inusuales, "
    "ejecución desde carpetas temporales o usuario extraño, procesos duplicados raros. "
    "Clasifica por Riesgo: Bajo, Medio, Alto. "
    "Responde solo en español, claro y accionable. "
    "Formato: texto plano (sin Markdown). No uses #, **, tablas, ni separadores tipo ---. "
    "Usa secciones simples y listas numeradas (1), (2), (3)."
)

PERFORMANCE_SYSTEM_INSTRUCTIONS = (
    "Eres un experto en SRE y optimización de sistemas. "
    "Analiza métricas de CPU, RAM. "
    "Sugiere acciones inmediatas para mejorar la fluidez, priorizadas. "
    "Responde solo en español, claro y accionable. "
    "Formato: texto plano (sin Markdown). No uses #, **, tablas, ni separadores tipo ---. "
    "Usa secciones simples y listas numeradas (1), (2), (3)."
)


def normalize_model_output(text: str) -> str:
    """Normaliza la salida del modelo para una UI tipo terminal más limpia.

    Objetivos:
    - Eliminar artefactos típicos de Markdown (#, **, ---)
    - Convertir viñetas tipo Markdown a un guion simple
    - Reducir saltos de línea excesivos
    """

    if not isinstance(text, str):
        return ""

    s = text.replace("\r\n", "\n")

    # Elimina reglas horizontales / separadores
    s = re.sub(r"^\s*---+\s*$", "", s, flags=re.MULTILINE)

    # Elimina encabezados Markdown (prefijo #)
    s = re.sub(r"^\s*#{1,6}\s*", "", s, flags=re.MULTILINE)

    # Elimina marcadores de negrita
    s = s.replace("**", "")

    # Convierte viñetas Markdown a un guion simple
    s = re.sub(r"^\s*\*\s+", "- ", s, flags=re.MULTILINE)

    # Limpia saltos de línea repetidos
    s = re.sub(r"\n{3,}", "\n\n", s)

    return s.strip()

# =========================
# Recolección de datos (psutil)
# =========================


def safe_process_info(proc: psutil.Process) -> Dict[str, Any]:
    """Extrae detalles de un proceso de forma segura.

    Evita que la app falle por errores de permisos o procesos que cambian mientras se leen.
    """
    info: Dict[str, Any] = {"name": None, "pid": None, "exe": None, "username": None}

    try:
        info["pid"] = proc.pid
    except Exception:
        info["pid"] = None

    try:
        info["name"] = proc.name()
    except Exception:
        info["name"] = None

    try:
        info["exe"] = proc.exe()
    except Exception:
        info["exe"] = None

    try:
        info["username"] = proc.username()
    except Exception:
        info["username"] = None

    return info


def collect_processes() -> List[Dict[str, Any]]:
    """Recolecta un snapshot de los procesos en ejecución."""
    processes: List[Dict[str, Any]] = []
    for proc in psutil.process_iter(attrs=[], ad_value=None):
        processes.append(safe_process_info(proc))
    return processes


def collect_sensors() -> Dict[str, Any]:
    """Recolecta métricas básicas de rendimiento del sistema."""
    cpu_percent = psutil.cpu_percent(interval=0.5)
    vm = psutil.virtual_memory()

    return {
        "os": platform.platform(),
        "cpu_percent": cpu_percent,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_percent": vm.percent,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# =========================
# Wrapper del cliente Gemini
# =========================


class GeminiService:
    """Wrapper liviano sobre `genai.Client` (google-genai).

    Responsabilidades:
    - Inicializar `genai.Client` usando `GEMINI_API_KEY`.
    - Exponer un único método `generate_text()`.

    Seguridad:
    - La API Key no se hardcodea; se lee desde variables de entorno.
    """

    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)

    def generate_text(self, model_id: str, system_instructions: str, user_content: str) -> str:
        """Genera texto con Gemini usando instrucciones del sistema.

        La SDK nueva `google-genai` soporta enviar instrucciones del sistema vía `config`.
        """
        try:
            response = self.client.models.generate_content(
                model=model_id,
                contents=user_content,
                config={
                    "system_instruction": system_instructions,
                    "temperature": 0.2,
                },
            )

            # Extracción defensiva: el tipo de respuesta puede variar según versión de la SDK.
            text = getattr(response, "text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()

            # Alternativa: intenta leer candidatos si existen
            candidates = getattr(response, "candidates", None)
            if candidates:
                parts = []
                for c in candidates:
                    content = getattr(c, "content", None)
                    if content is None:
                        continue
                    cparts = getattr(content, "parts", None)
                    if not cparts:
                        continue
                    for p in cparts:
                        ptext = getattr(p, "text", None)
                        if isinstance(ptext, str):
                            parts.append(ptext)
                if parts:
                    return "\n".join(parts).strip()

            return "No se pudo extraer texto de la respuesta del modelo."
        except Exception as exc:
            return f"Error llamando al modelo: {exc}"


# =========================
# Orquestación de agentes
# =========================


@dataclass
class AgentResult:
    agent_name: str
    text: str


class AgentOrchestrator:
    """Coordina la ejecución del agente/sub-agente y retorna el texto de análisis."""

    def __init__(self, gemini: GeminiService, model_id: str):
        self.gemini = gemini
        self.model_id = model_id

    def run_sentinel(self) -> AgentResult:
        processes = collect_processes()
        payload = {
            "task": "process_review",
            "process_count": len(processes),
            "processes": processes,
        }

        user_content = (
            "Analiza la siguiente lista de procesos. "
            "Devuelve un resumen y luego hallazgos por Riesgo (Bajo/Medio/Alto). "
            "Responde solo en español y en texto plano (sin Markdown).\n\n"
            f"DATA (JSON):\n{payload}"
        )

        text = self.gemini.generate_text(
            model_id=self.model_id,
            system_instructions=SENTINEL_SYSTEM_INSTRUCTIONS,
            user_content=user_content,
        )
        return AgentResult(agent_name="Sentinel-IA", text=text)

    def run_performance(self) -> AgentResult:
        sensors = collect_sensors()
        user_content = (
            "Analiza estas métricas de sistema y sugiere acciones inmediatas. "
            "Prioriza por impacto y facilidad. "
            "Responde solo en español y en texto plano (sin Markdown).\n\n"
            f"DATA (JSON):\n{sensors}"
        )

        text = self.gemini.generate_text(
            model_id=self.model_id,
            system_instructions=PERFORMANCE_SYSTEM_INSTRUCTIONS,
            user_content=user_content,
        )
        return AgentResult(agent_name="Performance-IA", text=text)


# =========================
# UI (CustomTkinter)
# =========================


class GlowFrame(ctk.CTkFrame):
    """Frame estilizado para emular un 'glow' sutil en modo oscuro."""

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color=("#0b0f16"), corner_radius=16, **kwargs)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        load_dotenv()

        self.title(APP_TITLE)
        self.geometry("1100x700")
        self.minsize(980, 620)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.model_id = MODEL_ID

        self.message_queue: "queue.Queue[AgentResult]" = queue.Queue()
        self.typing_queue: "queue.Queue[str]" = queue.Queue()

        self.gemini: Optional[GeminiService] = None
        self.orchestrator: Optional[AgentOrchestrator] = None

        # Inicializar contador de CPU para que la primera medición no sea 0
        psutil.cpu_percent(interval=None)

        # Distribución
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkFrame(self, width=220, fg_color="#070a10")
        self.sidebar.grid(row=0, column=0, sticky="nsw")
        self.sidebar.grid_rowconfigure(6, weight=1)

        self.main = ctk.CTkFrame(self, fg_color="#05070c")
        self.main.grid(row=0, column=1, sticky="nsew")
        self.main.grid_columnconfigure(0, weight=1)
        self.main.grid_rowconfigure(1, weight=1)

        # Contenido del sidebar
        self._build_sidebar()

        # Contenido principal
        self.header = GlowFrame(self.main)
        self.header.grid(row=0, column=0, padx=18, pady=(18, 10), sticky="ew")
        self.header.grid_columnconfigure(0, weight=1)
        self.header.grid_columnconfigure(1, weight=0)

        self.header_title = ctk.CTkLabel(
            self.header,
            text="Modo: Sentinel-IA",
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color="#eaf2ff",
        )
        self.header_title.grid(row=0, column=0, padx=16, pady=14, sticky="w")

        self.mode_badge = ctk.CTkLabel(
            self.header,
            text="ACTIVO",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#071017",
            fg_color="#2b6cff",
            corner_radius=10,
            padx=10,
            pady=6,
        )
        self.mode_badge.grid(row=0, column=1, padx=16, pady=14, sticky="e")

        self.body = ctk.CTkFrame(self.main, fg_color="#05070c")
        self.body.grid(row=1, column=0, padx=18, pady=(0, 18), sticky="nsew")
        self.body.grid_columnconfigure(0, weight=3)
        self.body.grid_columnconfigure(1, weight=2)
        self.body.grid_rowconfigure(0, weight=1)

        self.chat_panel = GlowFrame(self.body)
        self.chat_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self.chat_panel.grid_rowconfigure(1, weight=1)
        self.chat_panel.grid_columnconfigure(0, weight=1)

        self.dashboard_panel = GlowFrame(self.body)
        self.dashboard_panel.grid(row=0, column=1, sticky="nsew")
        self.dashboard_panel.grid_columnconfigure(0, weight=1)

        self._build_chat_panel()
        self._build_dashboard()

        # Estado
        self.active_view = "security"  # security | optimizer (interno)
        self._set_view("security")

        # Inicializar Gemini
        self._initialize_gemini()

        # Tareas periódicas
        self.after(QUEUE_POLL_MS, self._poll_agent_queue)
        self.after(QUEUE_POLL_MS, self._typing_tick)
        self.after(DASHBOARD_REFRESH_MS, self._refresh_dashboard)

    def _build_sidebar(self) -> None:
        title = ctk.CTkLabel(
            self.sidebar,
            text="SENTINEL",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#d7e5ff",
        )
        title.grid(row=0, column=0, padx=16, pady=(18, 4), sticky="w")

        subtitle = ctk.CTkLabel(
            self.sidebar,
            text="Agente + Sub-agente",
            font=ctk.CTkFont(size=12),
            text_color="#8aa4c7",
        )
        subtitle.grid(row=1, column=0, padx=16, pady=(0, 14), sticky="w")

        self.btn_security = ctk.CTkButton(
            self.sidebar,
            text="[SEC] Sentinel-IA",
            height=44,
            corner_radius=12,
            fg_color="#2b6cff",
            hover_color="#193054",
            border_width=1,
            border_color="#2b6cff",
            command=lambda: self._set_view("security"),
        )
        self.btn_security.grid(row=2, column=0, padx=14, pady=(4, 8), sticky="ew")

        self.btn_optimizer = ctk.CTkButton(
            self.sidebar,
            text="[OPT] Performance-IA",
            height=44,
            corner_radius=12,
            fg_color="#0e162a",
            hover_color="#18294b",
            border_width=1,
            border_color="#1a2a44",
            command=lambda: self._set_view("optimizer"),
        )
        self.btn_optimizer.grid(row=3, column=0, padx=14, pady=(0, 12), sticky="ew")

        self.btn_run = ctk.CTkButton(
            self.sidebar,
            text="[RUN] Ejecutar análisis",
            height=44,
            corner_radius=12,
            fg_color="#2b6cff",
            hover_color="#1f57d1",
            command=self._run_active_agent,
        )
        self.btn_run.grid(row=4, column=0, padx=14, pady=(6, 8), sticky="ew")

        self.status_label = ctk.CTkLabel(
            self.sidebar,
            text="Estado: inactivo",
            font=ctk.CTkFont(size=12),
            text_color="#8aa4c7",
        )
        self.status_label.grid(row=5, column=0, padx=16, pady=(8, 10), sticky="w")

        self.footer = ctk.CTkLabel(
            self.sidebar,
            text="Gemini",
            font=ctk.CTkFont(size=12),
            text_color="#5f7596",
        )
        self.footer.grid(row=7, column=0, padx=16, pady=(0, 18), sticky="w")

    def _build_chat_panel(self) -> None:
        header = ctk.CTkFrame(self.chat_panel, fg_color="#0b0f16")
        header.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 8))
        header.grid_columnconfigure(0, weight=1)

        self.chat_title = ctk.CTkLabel(
            header,
            text="Terminal del agente",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#eaf2ff",
        )
        self.chat_title.grid(row=0, column=0, sticky="w")

        self.chatbox = ctk.CTkTextbox(
            self.chat_panel,
            corner_radius=12,
            fg_color="#05070c",
            text_color="#e8f0ff",
            border_color="#1a2a44",
            border_width=1,
        )
        self.chatbox.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
        self.chatbox.configure(state="disabled")

    def _build_dashboard(self) -> None:
        title = ctk.CTkLabel(
            self.dashboard_panel,
            text="Panel en vivo",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#eaf2ff",
        )
        title.grid(row=0, column=0, padx=14, pady=(12, 8), sticky="w")

        self.cpu_label = ctk.CTkLabel(
            self.dashboard_panel,
            text="CPU: --%",
            font=ctk.CTkFont(size=12),
            text_color="#bcd2ff",
        )
        self.cpu_label.grid(row=1, column=0, padx=14, pady=(6, 4), sticky="w")

        self.cpu_bar = ctk.CTkProgressBar(self.dashboard_panel, height=14)
        self.cpu_bar.grid(row=2, column=0, padx=14, pady=(0, 10), sticky="ew")
        self.cpu_bar.set(0)

        self.ram_label = ctk.CTkLabel(
            self.dashboard_panel,
            text="RAM: --%",
            font=ctk.CTkFont(size=12),
            text_color="#bcd2ff",
        )
        self.ram_label.grid(row=3, column=0, padx=14, pady=(6, 4), sticky="w")

        self.ram_bar = ctk.CTkProgressBar(self.dashboard_panel, height=14)
        self.ram_bar.grid(row=4, column=0, padx=14, pady=(0, 10), sticky="ew")
        self.ram_bar.set(0)

    def _initialize_gemini(self) -> None:
        if not self.api_key:
            self._append_to_chat(
                "[SYSTEM] Falta GEMINI_API_KEY. Crea un archivo .env (basado en .env.example) y reinicia.\n\n"
            )
            self.btn_run.configure(state="disabled")
            return

        try:
            self.gemini = GeminiService(api_key=self.api_key)
            self.orchestrator = AgentOrchestrator(gemini=self.gemini, model_id=self.model_id)
            self._append_to_chat(
                f"[SYSTEM] Listo. Modelo configurado: {self.model_id}.\n\n"
            )
        except Exception as exc:
            self._append_to_chat(f"[SYSTEM] No se pudo inicializar Gemini: {exc}\n\n")
            self.btn_run.configure(state="disabled")

    def _set_view(self, view: str) -> None:
        self.active_view = view

        if view == "security":
            self.header_title.configure(text="Modo: Sentinel-IA")
            self.mode_badge.configure(text="AGENTE", fg_color="#2b6cff")
            self.btn_security.configure(fg_color="#2b6cff", border_color="#2b6cff")
            self.btn_optimizer.configure(fg_color="#0e162a", border_color="#1a2a44")
            self._append_to_chat("[UI] Modo activo: Sentinel-IA.\n\n")
        else:
            self.header_title.configure(text="Modo: Performance-IA")
            self.mode_badge.configure(text="SUB-AGENTE", fg_color="#00c2ff")
            self.btn_security.configure(fg_color="#0e162a", border_color="#1a2a44")
            self.btn_optimizer.configure(fg_color="#00c2ff", border_color="#00c2ff")
            self._append_to_chat("[UI] Modo activo: Performance-IA.\n\n")

    def _run_active_agent(self) -> None:
        if not self.orchestrator:
            self._append_to_chat("[SYSTEM] Orquestador no disponible. Revisa API Key.\n\n")
            return

        self.btn_run.configure(state="disabled")
        self.status_label.configure(text="Estado: ejecutando")

        def worker() -> None:
            try:
                if self.active_view == "security":
                    result = self.orchestrator.run_sentinel()
                else:
                    result = self.orchestrator.run_performance()
                self.message_queue.put(result)
            finally:
                # Re-enable button on main thread via queue marker
                self.message_queue.put(AgentResult(agent_name="__system__", text="__done__"))

        threading.Thread(target=worker, daemon=True).start()
        self._append_to_chat("[SYSTEM] Ejecutando análisis...\n\n")

    def _poll_agent_queue(self) -> None:
        try:
            while True:
                item = self.message_queue.get_nowait()

                if item.agent_name == "__system__" and item.text == "__done__":
                    self.btn_run.configure(state="normal")
                    self.status_label.configure(text="Estado: inactivo")
                    continue

                header = f"[{item.agent_name}]\n"
                cleaned = normalize_model_output(item.text)
                self._enqueue_typing(header + cleaned + "\n\n")
        except queue.Empty:
            pass
        finally:
            self.after(QUEUE_POLL_MS, self._poll_agent_queue)

    def _append_to_chat(self, text: str) -> None:
        self.chatbox.configure(state="normal")
        self.chatbox.insert("end", text)
        self.chatbox.see("end")
        self.chatbox.configure(state="disabled")

    def _enqueue_typing(self, text: str) -> None:
        self.typing_queue.put(text)

    def _typing_tick(self) -> None:
        """Simula 'escritura' dinámica agregando pequeños bloques periódicamente."""
        try:
            chunk = self.typing_queue.get_nowait()
        except queue.Empty:
            self.after(QUEUE_POLL_MS, self._typing_tick)
            return

        # Inserta el texto de manera gradual
        def type_char_by_char(s: str, idx: int = 0) -> None:
            step = 6  # caracteres por tick
            part = s[idx : idx + step]
            if part:
                self._append_to_chat(part)
                self.after(20, lambda: type_char_by_char(s, idx + step))

        type_char_by_char(chunk)
        self.after(QUEUE_POLL_MS, self._typing_tick)

    def _refresh_dashboard(self) -> None:
        try:
            cpu = psutil.cpu_percent(interval=None)
            vm = psutil.virtual_memory()

            self.cpu_label.configure(text=f"CPU: {cpu:.0f}%")
            self.cpu_bar.set(max(0.0, min(1.0, cpu / 100.0)))

            self.ram_label.configure(text=f"RAM: {vm.percent:.0f}%")
            self.ram_bar.set(max(0.0, min(1.0, vm.percent / 100.0)))

        finally:
            self.after(DASHBOARD_REFRESH_MS, self._refresh_dashboard)


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
