# Guía del equipo: de cero a tu primer Pull Request

**La idea en una frase:** el repo en GitHub es la carpeta compartida. `main` es la versión oficial y nadie la toca directo. Cada quien trabaja en **su rama**, que es una copia propia donde puede equivocarse sin romper nada. Cuando termina algo, pide que se una a `main` con un **Pull Request** (PR).

## Paso 0. Instalar lo necesario (una sola vez)

**Mac:** abre la app **Terminal** y corre:
```bash
git --version
python3.11 --version
```
Si alguno falla, instala Git con `xcode-select --install` y Python 3.11 desde python.org.

**Windows (Jesús):** instala **Git for Windows** (git-scm.com) y **Python 3.11** (python.org, marca "Add to PATH"). Usa siempre **Git Bash** como terminal, no CMD ni PowerShell.

## Paso 1. Decirle a Git quién eres (una sola vez)
Usa el mismo correo con el que te registraste en GitHub:
```bash
git config --global user.name "Tu Nombre"
git config --global user.email "tu_correo_de_github@ejemplo.com"
```

## Paso 2. Descargar el proyecto (una sola vez)
Elige una carpeta donde guardes tus proyectos y corre:
```bash
git clone https://github.com/DiegoMaldoo/proyecto-final-pipelines-distribuidos.git
cd proyecto-final-pipelines-distribuidos
```
Si GitHub pide contraseña, **no sirve la de tu cuenta**. Necesitas un token: GitHub → tu foto → Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate, con permiso `repo`. Pégalo como contraseña.

## Paso 3. Crear tu rama
Copia **solo la línea que te toca**:

| Persona | Comando |
|---|---|
| Diego M | `git checkout -b feature/coordinator` |
| Santiago | `git checkout -b feature/worker` |
| Diego L | `git checkout -b feature/pipelines-linear-mlp` |
| Isaac | `git checkout -b feature/pipeline-cnn` |
| Enrique | `git checkout -b feature/data-prep` |
| Jesús | `git checkout -b feature/docker-lan` |

Comprueba que estás en tu rama:
```bash
git branch
```
Debe aparecer un `*` junto al nombre de **tu** rama. Si ves `main` con el `*`, no escribas código todavía.

## Paso 4. Preparar Python (una sola vez)
```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Mac
source .venv/Scripts/activate      # Windows (Git Bash)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest
```
Al final debe decir **`4 passed`**. Mándale una captura a Diego M. Si algo falla, avisa antes de seguir.

Cada vez que abras una terminal nueva, vuelve a correr la línea `source .venv/...` de tu sistema.

## Paso 5. Leer tu módulo
Abre **`INSTRUCCIONES_MODULO.md`** dentro de tu carpeta. Ahí dice qué archivos crear y qué funciones exactas exponer. También lee el `README.md` de la raíz para ver el panorama.

**Tu carpeta:**
- Diego M: `coordinator/`, `proto/`, `shared/`
- Santiago: `worker/`
- Diego L: `pipelines/` (`base.py`, `linear.py`, `mlp.py`)
- Isaac: `pipelines/cnn.py`
- Enrique: `data_prep/` y `client/`
- Jesús: `docker/` y `dashboard/`

Si necesitas cambiar algo fuera de tu carpeta, **pídeselo a su dueño** por el grupo.

## Paso 6. Guardar tu trabajo (cada vez que avances)
```bash
git status
git add worker/
git commit -m "feat(worker): agrega bucle de heartbeat"
git push -u origin feature/worker
```
Cambia `worker/` y el nombre de la rama por los tuyos. Tres cosas a vigilar:
- `git status` debe mostrar archivos **solo de tu carpeta**. Si aparece algo ajeno, no lo agregues.
- **Nunca uses `git add .`**; agrega siempre tu carpeta por nombre.
- El `-u` solo se usa la primera vez. Después basta `git push`.

Haz commit y push **al menos una vez al día**, para no perder trabajo.

## Paso 7. Tu primer Pull Request
1. Entra al repo en GitHub. Verás un botón verde **Compare & pull request**. Púlsalo.
2. Revisa que **base: `main`** y **compare: tu rama**.
3. Título claro, por ejemplo: `Worker: heartbeat y registro`.
4. Pulsa **Create pull request** y avisa en el grupo.

Diego M revisa que solo toques tu carpeta, aprueba y hace el **Merge**.

## Paso 8. Traer lo que subieron los demás
Antes de empezar a programar cada día, y siempre después de que se une un PR:
```bash
git checkout main
git pull origin main
git checkout feature/tu-rama
git merge main
```
Si aparece un **conflicto**, no intentes arreglarlo solo: manda captura al grupo.

## Reglas de oro
1. Nunca hagas `git push` a `main` ni `git push --force`.
2. Edita solo tu carpeta.
3. Nunca subas datos pesados: nuScenes, `data/`, `.npy`, `.csv`, modelos `.pt` o `.pkl`. Se comparten por Drive o USB.
4. Haz `git pull` antes de programar, y commit y push seguido.

## Orden de trabajo y primera meta
- **Enrique va primero con los datos**, porque Diego L e Isaac los necesitan. Hasta que los suelte, ellos pueden usar datos falsos.
- **Santiago y Diego M** trabajan contra el contrato `proto/training_service.proto`, sin esperar el uno al otro.
- **Jesús** puede empezar ya con los Dockerfiles.
- **Meta:** cada quien sube su primer PR en 2 o 3 días, aunque sea parcial.
