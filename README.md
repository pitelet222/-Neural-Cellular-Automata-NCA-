# 🧬 Neural Cellular Automata (NCA)

**Vida artificial que aprende a crecer, auto-organizarse y regenerarse**

Implementación completa del paper "Growing Neural Cellular Automata" de Google Research. Ve células aprender a crecer desde una semilla hasta formar imágenes completas, y observa cómo se regeneran después de ser dañadas.

## 🎯 ¿Qué es esto?

Una **red neuronal que simula vida artificial**. Las células:
- 🌱 **Crecen** desde una semilla única
- 🧠 **Aprenden** reglas locales de actualización
- 🔄 **Se auto-organizan** en patrones complejos
- 💪 **Se regeneran** después de daño
- ♾️ **Persisten** indefinidamente una vez formadas

## ✨ Características

✅ **5 Presets Listos**: Lagarto 🦎, Flor 🌸, Mariposa 🦋, Fuego 🔥, Corazón ❤️
✅ **Entrenamiento Completo**: Pipeline automático con visualizaciones
✅ **Regeneración**: Aplica daño y observa la auto-reparación
✅ **Demo Interactivo**: Haz clic para dañar, observa crecer en tiempo real
✅ **Animaciones HD**: Exporta videos de crecimiento
✅ **Código Limpio**: Bien documentado y modular

## 🚀 Quick Start (5 minutos)

### 1. Instalación

```bash
cd "🧠 10. Neural Cellular Automata (NCA)"
pip install -r requirements.txt
```

### 2. Entrenar tu Primera NCA

```bash
# Entrenar lagarto (preset por defecto)
python train.py --preset lizard --quick

# O prueba otros:
python train.py --preset flower --quick
python train.py --preset butterfly --quick
```

Verás el entrenamiento en tiempo real con visualizaciones cada 500 pasos.

### 3. Demo Interactivo

```bash
python interactive_demo.py --preset lizard
```

**Controles:**
- 🖱️ **Click**: Aplica daño
- ⌨️ **Espacio**: Pausa/Resume
- ⌨️ **R**: Reset
- ⌨️ **S**: Guardar frame

## 📚 Cómo Funciona

### 1. Percepción (Perception)

Cada célula "ve" su vecindario usando filtros de Sobel:
```
Célula → [Sobel X, Sobel Y, Identidad] → Percepción
```

### 2. Actualización (Update)

Una red neuronal decide cómo cambiar:
```
Percepción → Dense(128) → ReLU → Dense(16) → Update
Nuevo Estado = Estado Antiguo + Update (residual connection)
```

### 3. Regla de Vida (Alive Rule)

Células con alpha > 0.1 están "vivas". Células muertas permanecen muertas.

### 4. Actualización Estocástica

Solo ~50% de células se actualizan cada paso (cell_fire_rate), creando dinámicas emergentes.

## 🎨 Arquitectura

```
Grid: 64×64 células
Canales por célula: 16
  - 4 primeros: RGBA (visible)
  - 12 restantes: estado oculto (aprendido)

Red Neuronal:
  Input: 48 canales (3 filtros × 16 canales)
  Hidden: 128 neuronas
  Output: 16 canales (update)

Parámetros: ~8,000
```

## 📖 Estructura del Proyecto

```
🧠 10. Neural Cellular Automata (NCA)/
├── config.py                 # Configuración central
├── nca_model.py             # Modelo de CA (percepción + update)
├── target_generator.py      # Generador de imágenes objetivo
├── train.py                 # Pipeline de entrenamiento
├── visualizer.py            # Visualizaciones y animaciones
├── interactive_demo.py      # Demo interactivo
├── requirements.txt         # Dependencias
├── README.md               # Este archivo
│
├── outputs/                # Visualizaciones generadas
├── models/                 # Modelos entrenados
├── targets/                # Imágenes objetivo
└── animations/            # Videos generados
```

## 🎮 Uso Avanzado

### Entrenar con Configuración Personalizada

```python
from config import CA_CONFIG, TRAINING_CONFIG, apply_preset
from train import train

# Modificar configuración
apply_preset('butterfly')
TRAINING_CONFIG['n_epochs'] = 5000
TRAINING_CONFIG['damage_prob'] = 0.7  # Más daño!

# Entrenar
model, losses = train()
```

### Crear Tu Propio Objetivo

```python
from target_generator import TARGET_CONFIG, create_target

# Usar tu emoji favorito
TARGET_CONFIG['target_type'] = 'emoji'
TARGET_CONFIG['emoji'] = '🐉'  # ¡Dragón!

target, image = create_target()
```

### Cargar y Usar Modelo Entrenado

```python
from nca_model import CAModel
from visualizer import create_video
import torch

# Cargar modelo
checkpoint = torch.load('models/nca_best_lizard.pt')
model = CAModel(
    n_channels=checkpoint['config']['n_channels'],
    hidden_channels=checkpoint['config']['hidden_channels']
)
model.load_state_dict(checkpoint['model_state_dict'])

# Crear video de 500 pasos
create_video(model, target, steps=500, save_path='my_video.mp4')
```

## 🔬 Experimentos Interesantes

### 1. Regeneración después de Daño

```python
from train import train
from visualizer import create_regeneration_demo

model, _ = train(preset='lizard')

# Video: crece 100 pasos, daño, regenera 100 pasos
create_regeneration_demo(
    model, target,
    growth_steps=100,
    damage_step=100,
    regen_steps=100,
    save_path='regeneration.mp4'
)
```

### 2. Comparar Múltiples Trayectorias

```python
from visualizer import create_comparison_grid

# Muestra 4 crecimientos diferentes en paralelo
create_comparison_grid(model, target, n_samples=4, steps=100)
```

### 3. Visualizar Todos los Canales

```python
from visualizer import visualize_channels

# Ver qué hace cada canal oculto
state = model(seed, steps=100)
visualize_channels(state[0])
```

## 🎓 Conceptos Clave que Aprenderás

### 1. Dinámica Local
Las células solo ven su vecindario inmediato, pero emergen patrones globales complejos.

### 2. Aprendizaje Emergente
No programas las reglas de crecimiento - la red las aprende por sí misma.

### 3. Auto-organización
El sistema se organiza sin control central, solo con reglas locales.

### 4. Robustez
Una vez entrenada, la NCA es robusta a daños y perturbaciones.

### 5. Persistencia
A diferencia de redes tradicionales, la NCA mantiene su estado indefinidamente.

## 📊 Parámetros de Configuración

### Arquitectura del CA
```python
CA_CONFIG = {
    'grid_size': 64,           # Tamaño de la cuadrícula
    'n_channels': 16,          # Canales por célula
    'perception_type': 'sobel', # Tipo de percepción
    'cell_fire_rate': 0.5,     # Prob. de actualización
    'alive_threshold': 0.1,    # Umbral de "vida"
    'seed_size': 8,            # Tamaño de la semilla
}
```

### Red Neuronal
```python
MODEL_CONFIG = {
    'hidden_channels': 128,    # Neuronas ocultas
    'activation': 'relu',      # Función de activación
    'use_residual': True,      # Conexiones residuales
}
```

### Entrenamiento
```python
TRAINING_CONFIG = {
    'n_epochs': 10000,         # Pasos de entrenamiento
    'batch_size': 8,           # Tamaño del batch
    'learning_rate': 2e-3,     # Tasa de aprendizaje
    'min_steps': 64,           # Pasos mínimos de crecimiento
    'max_steps': 96,           # Pasos máximos
    'damage_prob': 0.5,        # Prob. de aplicar daño
    'pool_size': 1024,         # Tamaño del pool de muestras
}
```

## 🎯 Presets Disponibles

| Preset | Emoji | Descripción | Dificultad |
|--------|-------|-------------|------------|
| **lizard** | 🦎 | Lagarto que regenera | ⭐⭐⭐ |
| **flower** | 🌸 | Flor hermosa | ⭐⭐ |
| **butterfly** | 🦋 | Mariposa simétrica | ⭐⭐⭐⭐ |
| **fire** | 🔥 | Efecto de fuego | ⭐⭐ |
| **heart** | ❤️ | Corazón latiente | ⭐⭐⭐ |

## 🐛 Troubleshooting

### Problema: El modelo no converge
**Solución**: Reduce `learning_rate` a 1e-3 o aumenta `hidden_channels` a 256

### Problema: Crece muy lento
**Solución**: Aumenta `min_steps` y `max_steps` en `TRAINING_CONFIG`

### Problema: Se "colapsa" después de entrenar
**Solución**: Aumenta `damage_prob` durante entrenamiento para hacerlo más robusto

### Problema: Patrones inestables
**Solución**: Aumenta `alive_threshold` para hacer células más "pegajosas"

## 📈 Tiempos de Entrenamiento

- **Quick (1000 steps)**: ~5-10 minutos en CPU, ~1-2 minutos en GPU
- **Full (10000 steps)**: ~30-60 minutos en CPU, ~10-15 minutos en GPU

## 🎬 Ejemplos de Salida

Después de entrenar, encontrarás:

```
outputs/
├── growth_step_500.png      # Visualización de crecimiento
├── growth_step_1000.png
├── loss_curve.png            # Curva de pérdida
└── final_growth_lizard.mp4   # Video completo

models/
├── nca_best_lizard.pt        # Mejor modelo
└── nca_final_lizard.pt       # Modelo final

animations/
└── growth.mp4                # Animaciones generadas
```

## 🔬 Inspiración y Referencias

Este proyecto está inspirado en:

1. **"Growing Neural Cellular Automata"** - Mordvintsev et al., 2020
   - Paper: https://distill.pub/2020/growing-ca/
   - Blog: https://ai.googleblog.com/2020/02/selforganizing-textures.html

2. **"Self-Organising Textures"** - Distill.pub
   - https://distill.pub/selforg/2021/textures/

3. **Game of Life** - John Conway
   - La inspiración original para autómatas celulares

## 💡 Ideas para Extender

1. **Múltiples Objetivos**: Entrenar para crecer diferentes formas secuencialmente
2. **3D NCA**: Extender a 3 dimensiones para estructuras volumétricas
3. **Textures**: Generar texturas procedurales que se auto-organizan
4. **Physics**: Añadir física simple (gravedad, fluidos)
5. **Evolution**: Evolucionar las reglas de actualización
6. **Interactive Art**: Usar como herramienta de arte generativo

## 🤝 Contribuir

Este es un proyecto educativo. Siéntete libre de:
- Experimentar con diferentes arquitecturas
- Crear nuevos presets
- Mejorar visualizaciones
- Optimizar el código

## 📝 Licencia

Este código es para uso educativo y de investigación.

## 🙏 Agradecimientos

- Google Research por el paper original
- Distill.pub por las visualizaciones inspiradoras
- La comunidad de PyTorch

## 📞 Soporte

Si tienes preguntas:
1. Lee este README completamente
2. Revisa los comentarios en el código
3. Experimenta con los parámetros
4. Prueba los ejemplos incluidos

---

**¡Disfruta viendo crecer la vida artificial! 🧬✨**

Creado con ❤️ para aprender sobre emergencia, auto-organización y complejidad.
