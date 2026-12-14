"""Configuration persistence, pre-loaded studio presets, and Spanish ? help catalog."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from platformdirs import user_config_dir

APP_NAME = "VozStudioAI"
CONFIG_DIR = Path(user_config_dir(APP_NAME, appauthor=False))
CONFIG_FILE = CONFIG_DIR / "config.json"

SAMPLE_RATE = 48000
FRAME_SIZE = 512  # ~10.67 ms per hop at 48 kHz


DEFAULT_MODULES: dict[str, dict[str, Any]] = {
    "noise_suppression": {
        "enabled": True,
        "strength": 75,
    },
    "echo_cancellation": {
        "enabled": True,
        "strength": 55,
        "ai_tail_gate": True,
    },
    "voice_clarity": {
        "enabled": True,
        "strength": 75,
        "anti_canned": True,
        "adaptive_ai": True,
    },
    "voice_enhancement": {
        "enabled": True,
        "strength": 60,
        "warmth": True,
        "compressor": True,
        "de_esser": True,
        "de_plosive": True,
    },
    "gain_boost": {
        "enabled": True,
        "gain_db": 8.0,
        "auto_gain": True,
        "target_dbfs": -14.0,
        "limiter": True,
    },
}


PRESETS: dict[str, dict[str, Any]] = {
    "voz_cristalina": {
        "id": "voz_cristalina",
        "name": "Voz Cristalina (Anti-Apagado)",
        "icon": "sparkles",
        "badge": "Recomendado",
        "description": (
            "Ideal para micrófonos con sonido apagado o volumen bajo. Elimina el tono "
            "enlatado, aporta brillo cristalino, nivela la ganancia con IA y limpia el ruido."
        ),
        "modules": {
            "noise_suppression": {"enabled": True, "strength": 75},
            "echo_cancellation": {"enabled": True, "strength": 55, "ai_tail_gate": True},
            "voice_clarity": {"enabled": True, "strength": 75, "anti_canned": True, "adaptive_ai": True},
            "voice_enhancement": {"enabled": True, "strength": 60, "warmth": True, "compressor": True, "de_esser": True, "de_plosive": True},
            "gain_boost": {"enabled": True, "gain_db": 8.0, "auto_gain": True, "target_dbfs": -14.0, "limiter": True},
        },
    },
    "reuniones": {
        "id": "reuniones",
        "name": "Reuniones (Zoom / Teams / Meet)",
        "icon": "video",
        "badge": "Oficina",
        "description": (
            "Máxima inteligibilidad para videollamadas. Bloquea teclado, ventiladores y eco de "
            "habitación manteniendo una voz firme, clara y constante."
        ),
        "modules": {
            "noise_suppression": {"enabled": True, "strength": 90},
            "echo_cancellation": {"enabled": True, "strength": 80, "ai_tail_gate": True},
            "voice_clarity": {"enabled": True, "strength": 65, "anti_canned": True, "adaptive_ai": True},
            "voice_enhancement": {"enabled": True, "strength": 45, "warmth": False, "compressor": True, "de_esser": True, "de_plosive": True},
            "gain_boost": {"enabled": True, "gain_db": 6.0, "auto_gain": True, "target_dbfs": -14.0, "limiter": True},
        },
    },
    "streaming": {
        "id": "streaming",
        "name": "Streaming & Podcast Pro",
        "icon": "radio",
        "badge": "Broadcast",
        "description": (
            "Sonido de estudio de radio/podcast: calidez en graves, compresión suave, control de "
            "sibilancias ('S') y reducción de ruido respetando risas y matices."
        ),
        "modules": {
            "noise_suppression": {"enabled": True, "strength": 60},
            "echo_cancellation": {"enabled": True, "strength": 45, "ai_tail_gate": True},
            "voice_clarity": {"enabled": True, "strength": 70, "anti_canned": True, "adaptive_ai": True},
            "voice_enhancement": {"enabled": True, "strength": 80, "warmth": True, "compressor": True, "de_esser": True, "de_plosive": True},
            "gain_boost": {"enabled": True, "gain_db": 7.0, "auto_gain": True, "target_dbfs": -13.0, "limiter": True},
        },
    },
    "ruido_extremo": {
        "id": "ruido_extremo",
        "name": "Entorno Ruidoso (IA Máxima)",
        "icon": "shield",
        "badge": "Aislamiento",
        "description": (
            "Para habitaciones con mucho eco, tráfico, aire acondicionado o PC con ventiladores "
            "fuertes. Activa el aislamiento neuronal al 100%."
        ),
        "modules": {
            "noise_suppression": {"enabled": True, "strength": 100},
            "echo_cancellation": {"enabled": True, "strength": 90, "ai_tail_gate": True},
            "voice_clarity": {"enabled": True, "strength": 60, "anti_canned": True, "adaptive_ai": True},
            "voice_enhancement": {"enabled": True, "strength": 50, "warmth": False, "compressor": True, "de_esser": True, "de_plosive": True},
            "gain_boost": {"enabled": True, "gain_db": 8.0, "auto_gain": True, "target_dbfs": -14.0, "limiter": True},
        },
    },
    "natural": {
        "id": "natural",
        "name": "Natural / Suave",
        "icon": "feather",
        "badge": "Ligero",
        "description": (
            "Intervención mínima para espacios silenciosos. Solo limpia el ruido de fondo sutil y "
            "aclara ligeramente sin cambiar el carácter natural de tu voz."
        ),
        "modules": {
            "noise_suppression": {"enabled": True, "strength": 40},
            "echo_cancellation": {"enabled": True, "strength": 25, "ai_tail_gate": False},
            "voice_clarity": {"enabled": True, "strength": 35, "anti_canned": True, "adaptive_ai": False},
            "voice_enhancement": {"enabled": True, "strength": 25, "warmth": True, "compressor": False, "de_esser": False, "de_plosive": False},
            "gain_boost": {"enabled": True, "gain_db": 4.0, "auto_gain": False, "target_dbfs": -16.0, "limiter": True},
        },
    },
    "original_ganancia": {
        "id": "original_ganancia",
        "name": "Original + Ganancia",
        "icon": "volume-2",
        "badge": "Limpio",
        "description": (
            "Sonido original de tu micrófono sin filtros ni IA. Todos los módulos vienen "
            "apagados por defecto salvo la ganancia para sonar más fuerte."
        ),
        "modules": {
            "noise_suppression": {"enabled": False, "strength": 75},
            "echo_cancellation": {"enabled": False, "strength": 55, "ai_tail_gate": True},
            "voice_clarity": {"enabled": False, "strength": 75, "anti_canned": True, "adaptive_ai": True},
            "voice_enhancement": {"enabled": False, "strength": 60, "warmth": True, "compressor": True, "de_esser": True, "de_plosive": True},
            "gain_boost": {"enabled": True, "gain_db": 8.0, "auto_gain": True, "target_dbfs": -14.0, "limiter": True},
        },
    },
    "personalizado": {
        "id": "personalizado",
        "name": "Personalizado",
        "icon": "sliders",
        "badge": "Tu ajuste",
        "description": (
            "Tu configuración manual guardada. Se activa automáticamente al mover cualquier control "
            "o al pulsar «Guardar personalizado»."
        ),
        "modules": copy.deepcopy(DEFAULT_MODULES),
    },
}


HELP_INFO: dict[str, dict[str, str]] = {
    "master_bypass": {
        "title": "Procesamiento Maestro (Activo / Bypass)",
        "tech": "Conmutación sin clics · 48 kHz Full-Band",
        "what": (
            "Interruptor general que activa o pausa toda la cadena de IA y estudio al instante. "
            "Permite comparar rápidamente cómo suena tu micrófono crudo frente a la voz mejorada."
        ),
        "when_on": (
            "Tu voz pasa por DeepFilterNet3, Silero VAD y los módulos de estudio activos antes de "
            "salir hacia el micrófono virtual."
        ),
        "when_off": (
            "Modo Bypass (A/B): el audio de tu micrófono físico pasa directo sin filtros ni ganancia "
            "extra hacia la salida virtual."
        ),
    },
    "routing": {
        "title": "Enrutamiento de Audio (Micrófono → Salida Virtual)",
        "tech": "WASAPI / VB-Audio Virtual Cable · 48 kHz",
        "what": (
            "Conecta tu micrófono físico (por ejemplo, tu micrófono USB Fifine) con el cable de audio "
            "virtual para crear un nuevo micrófono mejorado disponible en cualquier app de Windows."
        ),
        "when_on": (
            "Al elegir tu micrófono físico en Entrada y «CABLE Input (VB-Audio Virtual Cable)» en "
            "Salida, en Zoom, Discord, Teams u OBS debes elegir «CABLE Output (VB-Audio Virtual Cable)»."
        ),
        "when_off": (
            "Si seleccionas unos altavoces en lugar del cable virtual, las aplicaciones de llamadas no "
            "recibirán tu voz procesada y podrías generar acoplamiento acústico."
        ),
    },
    "presets": {
        "title": "Presets Pre-cargados de Estudio",
        "tech": "Perfiles acústicos calibrados · Cambio en vivo",
        "what": (
            "Configuraciones completas listas para un solo clic que ajustan simultáneamente la IA de "
            "ruido, anti-eco, claridad anti-enlatado, calidez vocal y ganancia inteligente."
        ),
        "when_on": (
            "Aplica al instante un balance probado para tu escenario (voz apagada, reuniones, streaming "
            "o entorno ruidoso) sin tener que ajustar cada parámetro desde cero."
        ),
        "when_off": (
            "Si modificas cualquier control manualmente, la app cambia al modo «Personalizado», que "
            "puedes guardar para reutilizar cuando quieras."
        ),
    },
    "monitor": {
        "title": "Monitor de Escucha en Vivo (Auriculares)",
        "tech": "Salida secundaria no bloqueante",
        "what": (
            "Envía una copia de tu voz ya procesada a tus auriculares para que escuches en tiempo "
            "real cómo te oyen los demás."
        ),
        "when_on": (
            "Escucharás tu propia voz mejorada con una latencia mínima. Úsalo únicamente con "
            "auriculares puestos para ajustar presets y volumen."
        ),
        "when_off": (
            "Recomendado durante llamadas o streams normales para no distraerte oyendo tu propia voz "
            "ni arriesgar eco si usas altavoces."
        ),
    },
    "ab_test": {
        "title": "Prueba Rápida 5s (Antes vs Después)",
        "tech": "Grabación dual simultánea en memoria",
        "what": (
            "Graba 5 segundos de tu voz capturando a la vez la señal original cruda y la señal "
            "procesada por la IA para que puedas compararlas con tus propios oídos."
        ),
        "when_on": (
            "Al pulsar el botón, habla con normalidad durante 5 segundos y luego reproduce ambos clips "
            "uno tras otro para verificar claridad, volumen y ausencia de ruido."
        ),
        "when_off": (
            "No se almacena ningún audio en disco; las grabaciones temporales viven solo en memoria RAM "
            "mientras haces tus pruebas."
        ),
    },
    "noise_suppression": {
        "title": "Eliminación de Ruido IA (DeepFilterNet3)",
        "tech": "Red Neuronal DeepFilterNet3 · 48 kHz Full-Band",
        "what": (
            "Modelo de inteligencia artificial de espectro completo (48 kHz) que separa la voz humana "
            "del ruido de ventiladores, PC, teclado, estática USB y sonido ambiente."
        ),
        "when_on": (
            "Suprime drásticamente el ruido de fondo sin recortar las frecuencias agudas ni dejar el "
            "típico efecto robótico o bajo el agua de los filtros básicos."
        ),
        "when_off": (
            "Todo el ruido ambiente y el zumbido de fondo del micrófono pasarán sin filtrar a la salida "
            "virtual."
        ),
    },
    "echo_cancellation": {
        "title": "Eliminación de Eco y Reverberación",
        "tech": "Desreverberación Espectral + Control IA",
        "what": (
            "Reduce los rebotes acústicos de paredes, techo y escritorio que hacen que la voz suene "
            "lejana, hueca o como dentro de una habitación vacía."
        ),
        "when_on": (
            "Tu voz se percibe más cercana, seca y directa («en cabina»), eliminando la cola de eco "
            "al final de cada frase."
        ),
        "when_off": (
            "Se conservará la reverberación natural de tu cuarto; útil solo si grabas en una sala ya "
            "tratada acústicamente y buscas ambiente natural."
        ),
    },
    "ai_tail_gate": {
        "title": "Puerta de Eco IA (Silero VAD)",
        "tech": "Detector de Voz Neuronal Silero VAD",
        "what": (
            "Usa la red neuronal Silero VAD para distinguir habla real de ecos residuales y pausas, "
            "atenuando suavemente las colas de reverberación cuando terminas de hablar."
        ),
        "when_on": (
            "Limpia por completo las colas de eco entre palabras y frases con ataque instantáneo (6 ms) "
            "para no cortar nunca el inicio de tus sílabas."
        ),
        "when_off": (
            "Solo actúa el supresor espectral continuo; los ecos largos entre pausas podrían notarse un "
            "poco más en cuartos muy reverberantes."
        ),
    },
    "voice_clarity": {
        "title": "Aclarar la Voz (Anti-Apagado / Anti-Enlatado)",
        "tech": "EQ Quirúrgico + Excitador Armónico + IA Adaptativa",
        "what": (
            "Diseñado específicamente para micrófonos que suenan apagados, oscuros o «enlatados». "
            "Limpia la zona nasal/cartón, realza la articulación de consonantes y restaura aire."
        ),
        "when_on": (
            "Destapa la voz al instante: desaparece la sensación de hablar dentro de una caja y las "
            "palabras ganan presencia, nitidez y definición profesional."
        ),
        "when_off": (
            "El micrófono conservará su curva tonal original (si suena apagado o congestionado, seguirá "
            "oyéndose igual)."
        ),
    },
    "anti_canned": {
        "title": "Filtro Anti-Enlatado (Corte 300–750 Hz)",
        "tech": "Filtros paramétricos Biquad de precisión",
        "what": (
            "Atenúa selectivamente las frecuencias medio-graves acumuladas (300 Hz y 750 Hz) que "
            "causan el clásico sonido a lata, cartón o micrófono tapado."
        ),
        "when_on": (
            "Elimina la congestión y el retumbo nasal, dejando espacio limpio para que la voz respire "
            "con claridad de estudio."
        ),
        "when_off": (
            "Mantiene intactos los medios-bajos originales; desactívalo solo si tu micrófono ya suena "
            "muy delgado o metálico."
        ),
    },
    "adaptive_ai": {
        "title": "Claridad Adaptativa con IA",
        "tech": "Análisis espectral guiado por Silero VAD",
        "what": (
            "Mientras hablas, la IA mide en tiempo real el balance entre cuerpo y brillo de tu voz y "
            "ajusta automáticamente ±2 dB la nitidez para evitar tanto la opacidad como el exceso de brillo."
        ),
        "when_on": (
            "Mantiene una claridad constante incluso si te acercas o te alejas ligeramente del micrófono."
        ),
        "when_off": (
            "La ecualización de claridad permanece fija según el deslizador de intensidad."
        ),
    },
    "voice_enhancement": {
        "title": "Mejorar la Voz (Estudio Broadcast)",
        "tech": "Cadena de Estudio: Calidez + Compresor + De-Esser",
        "what": (
            "Aplica el pulido final propio de un estudio de radio o podcast para que la voz suene "
            "llena, estable, presente y agradable durante horas de escucha."
        ),
        "when_on": (
            "Unifica las variaciones de volumen entre susurros y énfasis, añade presencia agradable y "
            "controla los sonidos agudos molestos."
        ),
        "when_off": (
            "Tu voz conserva toda su dinámica cruda sin compresión ni coloración de estudio."
        ),
    },
    "warmth": {
        "title": "Calidez Vocal (Cuerpo y Presencia)",
        "tech": "Low-Shelf 150 Hz + Saturación valvular (2.º/3.er armónico)",
        "what": (
            "Refuerza suavemente los graves fundamentales de la voz humana y añade micro-armónicos "
            "cálidos de consola analógica."
        ),
        "when_on": (
            "Aporta cuerpo y autoridad («voz de locutor») evitando que al aclarar la voz suene fina."
        ),
        "when_off": (
            "Sonido más neutro y ligero en graves; ideal si ya tienes una voz muy grave o hablas muy "
            "pegado al micrófono."
        ),
    },
    "compressor": {
        "title": "Compresor de Estudio",
        "tech": "Doble Compresor en Serie (Picos 4:1 + Nivelador 2.2:1)",
        "what": (
            "Combina dos compresores en serie: uno rápido que controla los picos repentinos y otro "
            "suave que nivela el volumen general para lograr una voz firme y constante."
        ),
        "when_on": (
            "Tus interlocutores te escucharán siempre al mismo nivel cómodo aunque gires la cabeza o "
            "bajes el tono al final de las frases."
        ),
        "when_off": (
            "Las palabras más suaves pueden perderse mientras las más fuertes suenan mucho más alto."
        ),
    },
    "de_esser": {
        "title": "De-Esser (Suavizar 'S' y Sibilancias)",
        "tech": "Control dinámico selectivo 5.5–9.5 kHz",
        "what": (
            "Detecta y atenúa únicamente los picos agudos de las letras 'S', 'CH' y 'T' sin apagar el "
            "resto del brillo de la voz."
        ),
        "when_on": (
            "Evita que las 'S' suenen silbantes o hirientes en auriculares cuando subes la claridad."
        ),
        "when_off": (
            "Las consonantes sibilantes pasan sin atenuación dinámica."
        ),
    },
    "de_plosive": {
        "title": "Filtro Anti-Pop (Suavizar 'P' y 'B')",
        "tech": "HPF 95 Hz (24 dB/oct) + De-Plosive dinámico 60–185 Hz",
        "what": (
            "Detecta y atenúa al instante los golpes de aire graves de las letras 'P' y 'B' antes de "
            "que saturen el compresor o la calidez vocal, sin adelgazar el resto de tu voz."
        ),
        "when_on": (
            "Elimina los 'puffs' y golpes secos al pronunciar 'P' o 'B' cerca del micrófono, manteniendo "
            "el cuerpo natural en el resto de las palabras."
        ),
        "when_off": (
            "Solo actúa el filtro base de 75 Hz; si hablas muy de frente y cerca del micrófono, las 'P' "
            "fuertes pueden golpear más."
        ),
    },
    "gain_boost": {
        "title": "Mejorar la Ganancia y Nivelación",
        "tech": "Preamplificador Limpio + Auto-Gain IA + Limitador",
        "what": (
            "Soluciona el problema de micrófonos con volumen bajo o apagado elevando la señal de forma "
            "limpia hasta niveles estándar de transmisión (-14 dBFS) sin distorsión."
        ),
        "when_on": (
            "Tu voz tendrá volumen potente, sólido y competitivo en Discord, Zoom, Teams y OBS sin "
            "tener que gritar ni forzar el gain de Windows al 100%."
        ),
        "when_off": (
            "La salida mantiene el volumen original del micrófono (habitualmente bajo en interfaces "
            "USB sin preamplificación extra)."
        ),
    },
    "auto_gain": {
        "title": "Auto-Ganancia Inteligente con IA",
        "tech": "AGC guiado por Silero VAD (Solo activa en voz)",
        "what": (
            "Ajusta automáticamente la ganancia para mantener tu voz alrededor de -14 dBFS, pero "
            "gracias a la IA Silero VAD solo ajusta cuando detecta voz real."
        ),
        "when_on": (
            "Si hablas más lejos o más bajo, sube el volumen automáticamente sin amplificar jamás el "
            "silencio ni los ruidos de teclado cuando estás callado."
        ),
        "when_off": (
            "Solo se aplica la ganancia manual fija en dB que elijas en el deslizador."
        ),
    },
    "limiter": {
        "title": "Limitador Anti-Distorsión (Clip Guard)",
        "tech": "Limitador Look-Ahead -1.0 dBFS",
        "what": (
            "Muro de protección digital que impide que cualquier risa fuerte, aplauso o grito "
            "supere los -1.0 dBFS."
        ),
        "when_on": (
            "Garantiza cero saturación, cero chasquidos y cero distorsión digital sin importar cuánto "
            "subas la ganancia."
        ),
        "when_off": (
            "Si subes demasiado la ganancia o hablas muy fuerte, el audio podría recortarse (clipping) "
            "y sonar distorsionado."
        ),
    },
    "compute_device": {
        "title": "Motor de Cómputo de IA (GPU / CPU)",
        "tech": "ONNX Runtime · RTX 4080 / Ryzen 9 5900X",
        "what": (
            "Selecciona el motor de hardware que ejecuta las redes neuronales de mejora vocal en "
            "tiempo real (DeepFilterNet3 y Silero VAD)."
        ),
        "when_on": (
            "En «Automático» la app mide y elige la ruta más rápida y estable en tu equipo (<1 ms por "
            "bloque de 10.67 ms), aprovechando tu hardware sin latencia perceptible."
        ),
        "when_off": (
            "Forzar un proveedor específico puede cambiar el uso entre GPU y CPU; si un modelo ONNX "
            "no es compatible con un operador CUDA concreto, la app cambia automáticamente a un motor "
            "seguro sin cortar el audio."
        ),
    },
    "windows_startup": {
        "title": "Arrancar Automáticamente con Windows",
        "tech": "Registro de usuario HKCU\\...\\Run (Sin privilegios admin)",
        "what": (
            "Registra VozStudio AI para que se inicie de forma silenciosa cada vez que enciendas tu PC "
            "e inicies sesión en Windows."
        ),
        "when_on": (
            "Tu micrófono virtual mejorado estará listo automáticamente desde el primer segundo para "
            "reuniones o streams, incluso minimizado en la bandeja del sistema."
        ),
        "when_off": (
            "Deberás abrir VozStudio AI manualmente cuando quieras usar el micrófono mejorado. Si lo "
            "deseas, la app puede preguntarte al iniciar si prefieres activarlo."
        ),
    },
}


def default_config() -> dict[str, Any]:
    return {
        "input_device": None,
        "output_device": None,
        "monitor_enabled": False,
        "monitor_device": None,
        "monitor_volume": 0.7,
        "processing_enabled": True,
        "compute_device": "auto",
        "active_preset": "voz_cristalina",
        "minimize_to_tray": True,
        "startup": {
            "enabled": False,
            "start_minimized": True,
            "prompt_answered": False,
            "ask_on_launch_if_disabled": True,
        },
        "custom_preset": copy.deepcopy(DEFAULT_MODULES),
        "modules": copy.deepcopy(PRESETS["voz_cristalina"]["modules"]),
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = copy.deepcopy(val)
    return result


def get_config_path() -> Path:
    env_override = os.environ.get("VOZSTUDIO_CONFIG_PATH")
    if env_override:
        return Path(env_override)
    return CONFIG_FILE


def load_config() -> dict[str, Any]:
    path = get_config_path()
    base = default_config()
    if not path.exists():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return _deep_merge(base, data)
    except Exception:
        pass
    return base


def save_config(cfg: dict[str, Any]) -> dict[str, Any]:
    path = get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)
    return cfg


def apply_preset_to_config(cfg: dict[str, Any], preset_id: str) -> dict[str, Any]:
    if preset_id not in PRESETS:
        raise KeyError(f"Preset desconocido: {preset_id}")
    updated = copy.deepcopy(cfg)
    if preset_id == "personalizado":
        updated["modules"] = _deep_merge(DEFAULT_MODULES, updated.get("custom_preset", {}))
    else:
        updated["modules"] = _deep_merge(DEFAULT_MODULES, PRESETS[preset_id]["modules"])
    updated["active_preset"] = preset_id
    return updated


def get_presets_payload(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for preset_id, meta in PRESETS.items():
        entry = copy.deepcopy(meta)
        if preset_id == "personalizado":
            entry["modules"] = _deep_merge(DEFAULT_MODULES, cfg.get("custom_preset", {}))
        items.append(entry)
    return items
