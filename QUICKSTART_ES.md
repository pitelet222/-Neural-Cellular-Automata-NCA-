# 🚀 Guía Rápida - Neural Cellular Automata

## Empieza en 3 Pasos (10 minutos)

### Paso 1: Instalar (2 minutos)

```bash
cd "🧠 10. Neural Cellular Automata (NCA)"
pip install -r requirements.txt
```

### Paso 2: Entrenar (5-10 minutos)

```bash
# Entrenar un lagarto 🦎 (modo rápido)
python train.py --preset lizard --quick
```

Verás:
```
🧠 10. Neural Cellular Automata (NCA)/
================================================================================
 NEURAL CELLULAR AUTOMATA TRAINING
================================================================================

🎯 Creating target image...
   Target shape: torch.Size([4, 64, 64])

🧠 Creating model...
   Channels: 16
   Hidden: 128
   Parameters: 8,192

🚀 Starting training for 1000 steps...

Training: 100%|████████████| 1000/1000 [05:23<00:00, loss=0.002145]

✅ Training complete!
```

### Paso 3: Ver Crecer (¡Lo más divertido!)

```bash
# Demo interactivo
python interactive_demo.py --preset lizard
```

**¡HAZ CLICK para aplicar daño y ver la regeneración!** 💥🔧

---

## ¿Qué Acabas de Crear?

Una **red neuronal que aprendió a:**
- 🌱 Crecer desde una célula
- 🧠 Auto-organizarse en un lagarto
- 💪 Regenerarse después de daño
- ♾️ Mantenerse viva indefinidamente

---

## Prueba Otros Emojis

```bash
# Flor hermosa 🌸
python train.py --preset flower --quick

# Mariposa simétrica 🦋
python train.py --preset butterfly --quick

# Fuego 🔥
python train.py --preset fire --quick

# Corazón ❤️
python train.py --preset heart --quick
```

---

## Crear Videos

```python
from visualizer import create_video
from nca_model import CAModel
from target_generator import create_target

model, target = load_model('lizard')
create_video(model, target, steps=200, save_path='mi_video.mp4')
```

---

## ¿Qué Hace Cada Archivo?

| Archivo | Qué Hace |
|---------|----------|
| `config.py` | ⚙️ Configuración (cámbiala para experimentar) |
| `nca_model.py` | 🧠 Modelo de CA (percepción + actualización) |
| `target_generator.py` | 🎯 Crea imágenes objetivo desde emojis |
| `train.py` | 🚂 Entrena el modelo |
| `visualizer.py` | 🎨 Crea visualizaciones y videos |
| `interactive_demo.py` | 🎮 Demo interactivo |

---

## Experimentos Rápidos

### 1. Más Daño Durante Entrenamiento
```python
# En config.py
TRAINING_CONFIG['damage_prob'] = 0.8  # 80% de probabilidad
```

### 2. Red Más Grande
```python
# En config.py
MODEL_CONFIG['hidden_channels'] = 256  # Más neuronas
```

### 3. Crecimiento Más Lento
```python
# En config.py
TRAINING_CONFIG['min_steps'] = 96
TRAINING_CONFIG['max_steps'] = 128
```

---

## Controles del Demo Interactivo

| Tecla/Click | Acción |
|-------------|--------|
| 🖱️ **Click** | Aplica daño donde clickeas |
| ⌨️ **Espacio** | Pausa / Resume |
| ⌨️ **R** | Reset (volver a semilla) |
| ⌨️ **S** | Guardar frame actual |
| 🔴 **Botón Record** | Grabar video de 200 pasos |

---

## Lo Que Verás

### Durante Entrenamiento:
- 📊 Barra de progreso con pérdida en tiempo real
- 📈 Visualizaciones cada 500 pasos
- 💾 Modelo guardado cada 1000 pasos

### Después:
```
outputs/
├── growth_step_500.png    ← Crecimiento paso 500
├── growth_step_1000.png   ← Crecimiento paso 1000
├── loss_curve.png         ← Curva de pérdida
└── final_growth_lizard.mp4 ← Video completo!

models/
├── nca_best_lizard.pt     ← Mejor modelo
└── nca_final_lizard.pt    ← Modelo final
```

---

## Problemas Comunes

### ❌ "No module named 'torch'"
```bash
pip install torch torchvision
```

### ❌ "CUDA out of memory"
```python
# En config.py, reduce:
TRAINING_CONFIG['batch_size'] = 4
```

### ❌ El modelo no aprende (loss no baja)
```python
# Entrena por más tiempo:
python train.py --preset lizard --steps 5000
```

---

## Tips Pro 💡

1. **Empieza con `--quick`** para probar rápido
2. **Usa GPU** si tienes (10x más rápido)
3. **Experimenta con `damage_prob`** para hacerlo más robusto
4. **Prueba diferentes presets** - cada uno tiene personalidad única
5. **Guarda tus mejores modelos** - son reproducibles!

---

## Siguiente Nivel

Lee el [README.md](README.md) completo para:
- 🔬 Experimentos avanzados
- 🎓 Conceptos teóricos profundos
- 💻 Personalización completa
- 🎨 Crear tus propios objetivos

---

**¡Disfruta viendo crecer la vida artificial! 🧬✨**

¿Preguntas? Revisa `README.md` o los comentarios en el código.
