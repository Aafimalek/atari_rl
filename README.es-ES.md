

# Red Q Profunda (DQN) para Atari Breakout 🎮🤖

Una implementación completa en PyTorch del algoritmo de Red Q Profunda (DQN) del artículo pionero de DeepMind ["Playing Atari with Deep Reinforcement Learning"](https://arxiv.org/abs/1312.5602) (Mnih et al., 2013). Este proyecto entrena con éxito un agente de IA para jugar a Atari Breakout utilizando aprendizaje por refuerzo profundo.

![Resultados del Entrenamiento](training_results.png)

## 📊 Resultados

Después de **6 millones de pasos de entrenamiento** (~15 horas en GPU), el agente logró:

- **Puntuación Media**: 35.20 ± 3.60
- **Puntuación Máxima**: 49.00
- **Puntuación Mínima**: 29.00

Esto representa una **mejora de ~35x** respecto al juego aleatorio (puntuación típica: ~1-2), lo que demuestra que el agente aprendió estrategias efectivas para romper ladrillos y mantener el control de la pelota.

### Visualización del Rendimiento

| Progreso del Entrenamiento | Rendimiento de Prueba |
|-------------------|------------------|
| ![Resultados del Entrenamiento](training_results.png) | ![Resultados de Prueba](test_results.png) |

| Detalles del Episodio | Resumen de Rendimiento |
|----------------|---------------------|
| ![Episodio Detallado](detailed_ep.png) | ![Resumen de Rendimiento](performance%20summary.png) |

### Videos de Gameplay

El agente entrenado demuestra un juego estratégico, rastreando efectivamente la pelota y posicionando la paleta:

- 🎥 [Gameplay Episodio 2](gameplay_episode_2.mp4)
- 🎥 [Gameplay Episodio 3](gameplay_episode_3.mp4)

---

## 🎯 Descripción General del Proyecto

Esta implementación recrea fielmente el algoritmo DQN que marcó un hito en el aprendizaje por refuerzo profundo al combinar:

1. **Redes Neuronales Profundas** para la aproximación de funciones
2. **Q-Learning** para la toma de decisiones basada en valores
3. **Reproducción de Experiencia (Experience Replay)** para un entrenamiento estable
4. **Redes Objetivo (Target Networks)** para la convergencia

El resultado es un agente que aprende directamente a partir de entradas de píxeles sin procesar, sin características diseñadas a mano ni conocimiento específico sobre el juego.

---

## 🏗️ Arquitectura

### Estructura de la Red

La Red Q Profunda sigue la arquitectura exacta del artículo:

```
Entrada: 84×84×4 (4 frames en escala de grises apilados)
│
├─ Capa Conv 1:  32 filtros, kernel 8×8, stride 4, ReLU
├─ Capa Conv 2:  64 filtros, kernel 4×4, stride 2, ReLU
├─ Capa Conv 3:  64 filtros, kernel 3×3, stride 1, ReLU
│
├─ Aplanar (Flatten)
│
├─ Capa Fully Connected 1:  512 unidades, ReLU
└─ Capa Fully Connected 2:  4 unidades (salidas de acción)
```

**Total de Parámetros**: ~1,6 millones

### Pipeline de Preprocesamiento de Frames

```
Frame RGB (210×160×3)
    ↓
Conversión a Escala de Grises
    ↓
Redimensionar a 84×84
    ↓
Apilar 4 frames consecutivos
    ↓
Tensor de entrada 84×84×4 para la red
```

Este preprocesamiento:
- **Reduce la dimensionalidad** de 100,800 a 28,224 valores
- **Captura el movimiento** mediante el apilamiento de frames
- **Mantiene el estado del juego** (velocidad de la pelota, posición de la paleta)

---

## 🔬 Detalles del Algoritmo

### Componentes Principales

#### 1. Memoria de Reproducción de Experiencia (Experience Replay)
- **Capacidad**: 1,000,000 de transiciones
- **Propósito**: Romper las correlaciones temporales en los datos de entrenamiento
- **Muestreo**: Minibatches aleatorios de 32 transiciones

Almacena tuplas: `(state, action, reward, next_state, done)`

#### 2. Red Objetivo (Target Network)
- **Frecuencia de Actualización**: Cada 10,000 pasos
- **Propósito**: Estabilizar los objetivos de Q-value durante el entrenamiento
- **Mecanismo**: Copia periódica de los pesos de la red de política

#### 3. Exploración Epsilon-Greedy
- **ε Inicial**: 1.0 (100% de acciones aleatorias)
- **ε Final**: 0.1 (10% de acciones aleatorias)
- **Decaimiento**: Lineal durante 1,000,000 de frames
- **Estrategia**: Equilibrar exploración vs. explotación

### Proceso de Entrenamiento

```python
for step in range(6_000_000):
    1. Seleccionar acción usando política ε-greedy
    2. Ejecutar acción, observar recompensa y próximo estado
    3. Almacenar transición en la memoria de replay
    
    if step > 50,000:  # Después de la exploración inicial
        4. Muestrear minibatch aleatorio (32 muestras)
        5. Calcular objetivos de Q-learning usando la red objetivo
        6. Realizar descenso de gradiente en la red de política
    
    if step % 10,000 == 0:
        7. Actualizar red objetivo (copiar pesos de la política)
    
    8. Deceir epsilon linealmente
```

### Función de Pérdida

Utiliza **Pérdida de Huber** (smooth L1 loss) para mayor robustez:

```python
target = reward + γ × max_a' Q_target(next_state, a')
loss = HuberLoss(Q_policy(state, action), target)
```

---

## 📈 Hiperparámetros

Todos los hiperparámetros siguen el artículo original de DQN:

| Parámetro | Valor | Descripción |
|-----------|-------|-------------|
| **Tamaño Memoria Replay** | 1,000,000 | Transiciones máximas almacenadas |
| **Inicio de Aprendizaje** | 50,000 | Exploración aleatoria antes de aprender |
| **Tamaño de Batch** | 32 | Tamaño de minibatch para entrenamiento |
| **Factor de Descuento (γ)** | 0.99 | Importancia de la recompensa futura |
| **Frec. Actualización Objetivo** | 10,000 | Pasos entre actualizaciones de objetivo |
| **Tasa de Aprendizaje** | 0.00025 | Tasa de aprendizaje de RMSprop |
| **Optimizador** | RMSprop | Método de tasa de aprendizaje adaptativa |
| **Epsilon Inicial** | 1.0 | Tasa de exploración inicial |
| **Epsilon Final** | 0.1 | Tasa de exploración mínima |
| **Decaimiento Epsilon** | 1,000,000 | Frames para enfriamiento de epsilon |
| **Apilamiento de Frames** | 4 | Frames consecutivos apilados |
| **Tamaño de Frame** | 84×84 | Dimensiones del frame preprocesado |

---

## 🚀 Inicio Rápido

### Prerrequisitos

```bash
# Dependencias principales
torch
gymnasium[atari]
gymnasium[accept-rom-license]
ale-py

# Utilidades
numpy
opencv-python
matplotlib
```

### Instalación

1. **Clonar el repositorio**:
```bash
git clone https://github.com/Aafimalek/atari_rl
cd atari_rl
```

2. **Instalar dependencias**:
```bash
pip install gymnasium[atari] gymnasium[accept-rom-license] ale-py
pip install torch opencv-python numpy matplotlib
```

3. **Abrir el notebook**:
```bash
jupyter notebook atari-dqn.ipynb
```

### Inicio Rápido

**Entrenar un nuevo agente**:

```python
# Configurar entorno
class Config:
    ENV_NAME = "ALE/Breakout-v5"  # Cambiar a cualquier juego de Atari
    TOTAL_TIMESTEPS = 6_000_000
    # ... otras configuraciones

# Entrenar
agent, rewards, losses = train_dqn_resume(config)
```

**Probar un agente entrenado**:

```python
# Cargar modelo entrenado
agent.load('dqn_final_6000000.pt')

# Evaluar rendimiento
test_rewards = test_agent(agent, num_episodes=10)
```

**Cambiar el juego**:

```python
# Juegos de Atari disponibles:
ENV_NAME = "ALE/Pong-v5"
ENV_NAME = "ALE/SpaceInvaders-v5"
ENV_NAME = "ALE/Seaquest-v5"
ENV_NAME = "ALE/MsPacman-v5"
# ... más de 50 juegos disponibles
```

---

## 📁 Estructura del Proyecto

```
atari_rl/
│
├── atari-dqn.ipynb              # Notebook principal de entrenamiento
├── atari-dqn-test.ipynb         # Pruebas y evaluación
│
├── dqn_checkpoint_4200000.pt    # Checkpoint a los 4.2M pasos (19MB)
├── dqn_final_6000000.pt         # Modelo final entrenado (19MB)
│
├── training_results.png         # Curvas de entrenamiento
├── test_results.png             # Rendimiento de prueba
├── detailed_ep.png              # Análisis a nivel de episodio
├── performance summary.png      # Métricas de rendimiento general
├── final_summary.png            # Resumen de resultados finales
├── compare.png                  # Visualizaciones comparativas
│
├── gameplay_episode_2.mp4       # Video de gameplay #1
├── gameplay_episode_3.mp4       # Video de gameplay #2
│
├── 1312.5602v1.pdf             # Artículo original de DQN
└── README.md                    # Este archivo
```

---

## 💡 Aspectos Destacados de la Implementación

### Componentes Principales del Código

#### 1. Red DQN (clase `DQN`)
```python
class DQN(nn.Module):
    def __init__(self, input_channels, num_actions):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1 = nn.Linear(3136, 512)
        self.fc2 = nn.Linear(512, num_actions)
```

#### 2. Memoria de Replay (clase `ReplayMemory`)
- Buffer circular con capacidad de 1M
- Muestreo aleatorio eficiente
- Basado en Numpy para mayor velocidad

#### 3. Agente DQN (clase `DQNAgent`)
- Gestiona redes de política y objetivo
- Implementa selección de acción epsilon-greedy
- Maneja actualizaciones de Q-learning con pérdida de Huber
- Guardado/carga de checkpoints

#### 4. Wrapper de Entorno (clase `AtariEnv`)
- Pipeline de preprocesamiento de frames
- Lógica de apilamiento de frames
- Manejo de acciones/observaciones

---

## 📊 Detalles del Entrenamiento

### Cronograma de Entrenamiento

- **Pasos Totales de Entrenamiento**: 6,000,000
- **Duración del Entrenamiento**: ~15 horas en GPU de Kaggle (T4)
- **Episodios Completados**: 1,689
- **FPS**: ~115 frames/segundo
- **Epsilon Final**: 0.1

### Fases de Entrenamiento

1. **Exploración Aleatoria** (0-50K pasos): Llenar la memoria de replay
2. **Aprendizaje Inicial** (50K-1M pasos): Epsilon decae a 0.1
3. **Refinamiento de Política** (1M-6M pasos): Mejora estable de la política

### Hitos de Rendimiento

| Paso | Recompensa Media | Recompensa Máx | Notas |
|------|-------------|------------|-------|
| 0 | ~1.0 | ~2.0 | Política aleatoria |
| 1M | ~8.0 | ~15.0 | Control básico de paleta |
| 3M | ~20.0 | ~35.0 | Posicionamiento estratégico |
| 6M | ~35.2 | ~49.0 | Juego casi óptimo |

### Checkpointing

Los modelos se guardan:
- **Cada 100,000 pasos** durante el entrenamiento
- **Al finalizar**: `dqn_final_6000000.pt`
- Incluye: pesos de la red, estado del optimizador, conteo de pasos, epsilon

---

## 🔧 Personalización

### Entrenamiento en Kaggle

Esta implementación está optimizada para notebooks de Kaggle:

1. **Subir notebook** a Kaggle
2. **Habilitar GPU** (Configuración → Acelerador → GPU T4 x2)
3. **Ejecutar todas las celdas**
4. **Monitorear progreso** (logs cada 10K pasos)

**Características específicas de Kaggle**:
- Instala dependencias automáticamente
- Soporte para reanudación de checkpoints
- Buffer de replay eficiente en memoria
- Seguimiento de progreso con ETA

### Reducir el Tiempo de Entrenamiento

Para experimentación más rápida:

```python
# Prueba rápida (2-3 horas)
TOTAL_TIMESTEPS = 1_000_000

# Prueba media (8-10 horas)
TOTAL_TIMESTEPS = 3_000_000

# Entrenamiento completo (50+ horas)
TOTAL_TIMESTEPS = 10_000_000
```

### Optimización de Memoria

Si hay problemas de memoria:

```python
# Reducir memoria de replay
REPLAY_MEMORY_SIZE = 500_000  # Por defecto: 1M

# Reducir tamaño de batch
BATCH_SIZE = 16  # Por defecto: 32
```

---

## 🎮 Juegos Compatibles

La implementación funciona con cualquier juego de Atari 2600. Elecciones populares:

| Juego | Dificultad | Rendimiento Esperado |
|------|-----------|---------------------|
| **Breakout** | Fácil | 30-50 después de 6M pasos |
| **Pong** | Fácil | 15-20 después de 3M pasos |
| **Space Invaders** | Medio | 500-1000 después de 10M pasos |
| **Seaquest** | Difícil | Varía significativamente |
| **Ms. Pac-Man** | Difícil | Requiere entrenamiento extendido |

---

## 📈 Monitoreo del Entrenamiento

### Métricas en Tiempo Real (cada 10K pasos)

```
Paso: 5,990,000/6,000,000 (99.8%)
FPS: 115.1 | ETA: ~0.0 horas
Epsilon: 0.1000
Episodios: 1689
Recompensa Media (últimos 10): 29.60
Recompensa Máx: 49.00
Pérdida Media: 0.0021
Tamaño Memoria: 1,000,000
```

### Métricas de Evaluación

- **Recompensas por Episodio**: Puntuación total por partida
- **Pérdida de Entrenamiento**: Error TD de Q-learning
- **Decaimiento de Epsilon**: Tasa de exploración a lo largo del tiempo
- **FPS**: Velocidad de entrenamiento

---

## 🧪 Pruebas y Evaluación

### Resultados de Prueba

10 episodios de evaluación después del entrenamiento:

```
Episodio 1: Recompensa = 36.00
Episodio 2: Recompensa = 36.00
Episodio 3: Recompensa = 29.00
Episodio 4: Recompensa = 42.00
Episodio 5: Recompensa = 30.00
Episodio 6: Recompensa = 36.00
Episodio 7: Recompensa = 37.00
Episodio 8: Recompensa = 33.00
Episodio 9: Recompensa = 38.00
Episodio 10: Recompensa = 35.00

Resultados de Prueba:
Recompensa Media: 35.20 ± 3.60
Recompensa Min: 29.00
Recompensa Max: 42.00
```

### Protocolo de Evaluación

```python
def test_agent(agent, num_episodes=10):
    """Probar agente entrenado con política greedy (ε = 0)"""
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        
        while not done:
            action = agent.select_action(state, evaluate=True)
            state, reward, done, _ = env.step(action)
            episode_reward += reward
        
        print(f"Episodio {episode + 1}: Recompensa = {episode_reward:.2f}")
```

---

## 🛠️ Solución de Problemas

### Problemas Comunes

**1. Errores de Instalación**

```bash
# Si gymnasium[atari] falla:
pip install gymnasium ale-py --upgrade
pip install "gymnasium[accept-rom-license]"

# Si no se encuentran los ROMs de ALE:
ale-import-roms --import-from-pkg atari_py.atari_roms
```

**2. Memoria Insuficiente**

```python
# Reducir tamaño de memoria de replay
REPLAY_MEMORY_SIZE = 500_000  # o 250_000

# Usar tamaño de batch más pequeño
BATCH_SIZE = 16
```

**3. Entrenamiento Lento**

- ✅ Asegúrate de que la GPU esté habilitada
- ✅ Verificar disponibilidad de CUDA: `torch.cuda.is_available()`
- ✅ Monitorear uso de GPU: `nvidia-smi`
- ✅ Reducir sobrecarga de preprocesamiento de frames

**4. El Agente No Aprende**

- ✅ Esperar hasta `LEARNING_STARTS` (50K pasos)
- ✅ Verificar que epsilon está decayendo
- ✅ Revisar valores de pérdida (deben ser > 0)
- ✅ Asegurarse de que la memoria de replay se está llenando

---

## 📚 Antecedentes y Teoría

### Fundamentos de Q-Learning

El agente aprende una **función de valor-acción** Q(s, a) que estima la recompensa esperada al tomar la acción *a* en el estado *s*:

```
Q(s, a) = E[R_t + γ·R_{t+1} + γ²·R_{t+2} + ... | s_t = s, a_t = a]
```

La **política óptima** consiste en elegir siempre la acción con el mayor Q-value:

```
π*(s) = argmax_a Q*(s, a)
```

### Aprendizaje Profundo Q (Deep Q-Learning)

DQN aproxima Q(s, a) con una red neuronal Q(s, a; θ):

1. **Entrada**: Estado (4 frames apilados)
2. **Salida**: Q-value para cada acción
3. **Entrenamiento**: Minimizar el error TD usando descenso de gradiente

### Por Qué Funciona

**Reproducción de Experiencia (Experience Replay)** rompe correlaciones:
- Los frames consecutivos están altamente correlacionados
- El muestreo aleatorio del buffer de replay proporciona muestras i.i.d.
- Permite múltiples pasadas sobre transiciones raras

**Red Objetivo (Target Network)** estabiliza el aprendizaje:
- Las actualizaciones de Q-learning persiguen un objetivo móvil (bootstrap)
- Una red objetivo fija proporciona objetivos de regresión estables
- Se actualiza periódicamente (cada 10K pasos)

**Apilamiento de Frames (Frame Stacking)** captura movimiento:
- Un frame individual carece de información de velocidad
- 4 frames revelan la dirección y velocidad de la pelota
- Esencial para la toma de decisiones óptima

---

## 🔬 Extensiones de Investigación

### Mejoras Posibles

Esta implementación utiliza el DQN original de 2013. Desde entonces se han propuesto varias mejoras:

1. **Double DQN** (2015): Reduce el sesgo de sobreestimación
2. **Dueling DQN** (2016): Flujos separados de valor/ventaja
3. **Reproducción Prioritaria (Prioritized Replay)** (2016): Muestrear transiciones importantes con mayor frecuencia
4. **Rainbow DQN** (2017): Combina múltiples mejoras
5. **Redes Ruidosas (Noisy Networks)** (2017): Ruido de parámetros para exploración

### Ideas para Experimentación

- 🔹 Entrenar en múltiples juegos
- 🔹 Comparar diferentes hiperparámetros
- 🔹 Implementar aprendizaje por currículo
- 🔹 Añadir retornos de múltiples pasos (n-step Q-learning)
- 🔹 Visualizar características aprendidas (mapas de activación)
- 🔹 Analizar casos de falla

---

## 📖 Referencias

### Artículos

1. **Artículo Original de DQN**:  
   Mnih, V., et al. (2013). "Playing Atari with Deep Reinforcement Learning"  
   [[arXiv:1312.5602]](https://arxiv.org/abs/1312.5602)

2. **Artículo Nature DQN** (Versión extendida):  
   Mnih, V., et al. (2015). "Human-level control through deep reinforcement learning"  
   *Nature*, 518(7540), 529-533.

3. **Double DQN**:  
   van Hasselt, H., Guez, A., & Silver, D. (2016). "Deep Reinforcement Learning with Double Q-learning"  
   [[arXiv:1509.06461]](https://arxiv.org/abs/1509.06461)

4. **Dueling DQN**:  
   Wang, Z., et al. (2016). "Dueling Network Architectures for Deep Reinforcement Learning"  
   [[arXiv:1511.06581]](https://arxiv.org/abs/1511.06581)

5. **Rainbow**:  
   Hessel, M., et al. (2017). "Rainbow: Combining Improvements in Deep Reinforcement Learning"  
   [[arXiv:1710.02298]](https://arxiv.org/abs/1710.02298)

### Referencias de Código

- **CleanRL**: Implementaciones limpias de algoritmos de RL  
  [github.com/vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl)

- **OpenAI Baselines**: Implementaciones de referencia  
  [github.com/openai/baselines](https://github.com/openai/baselines)

- **Stable-Baselines3**: Algoritmos de RL listos para producción  
  [github.com/DLR-RM/stable-baselines3](https://github.com/DLR-RM/stable-baselines3)

### Recursos de Aprendizaje

- **Sutton & Barto**: "Reinforcement Learning: An Introduction" (disponible gratuitamente en línea)
- **DeepMind x UCL Lecture Series**: Videos de curso de RL
- **OpenAI Spinning Up**: Recurso educativo de RL

---

## 🤝 Contribuciones

¡Las contribuciones son bienvenidas! Áreas de mejora:

- 🔧 Implementar mejoras de Rainbow DQN
- 📊 Añadir logging de TensorBoard
- 🎨 Mejorar herramientas de visualización
- 📝 Añadir más documentación
- 🧪 Añadir pruebas unitarias
- 🎮 Soportar más entornos

---

## 📝 Licencia

Este código se proporciona con fines **educativos**. Por favor, cita el artículo original de DeepMind si utilizas esta implementación en tu investigación.

---

## 🙏 Agradecimientos

- Equipo de **DeepMind** por pionerar la investigación de DQN
- **CleanRL** por la inspiración en la implementación  
- **Kaggle** por proporcionar recursos GPU gratuitos
- **OpenAI Gymnasium** por los entornos de Atari
- La **comunidad open-source de RL** por recursos y apoyo

---

## 📞 Contacto y Soporte

Para preguntas, incidencias o discusiones:
- Abre un issue en GitHub
- Revisa los issues existentes para encontrar soluciones
- Consulta el artículo original para detalles del algoritmo

---

<div align="center">

**🎮 ¡Feliz Entrenamiento! 🤖**

*"La única forma de hacer un gran trabajo es amar lo que haces."*

</div>
