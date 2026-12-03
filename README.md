# Graficador 3D de series de dos variables



## Descripcion
Graficadora que muestra una funcion de dos variables independientes hecha para la actividad del coloquio de Variable Compleja y Ecuaciones Diferenciales.
El usuario ingresa el termino general U_n(x,t) como texto, selecciona el rango de n y el programa genera la superficie correspondiente. La funcion ingresada puede guardarse para que se cargue automaticamente en la proxima ejecucion.



## Requisitos
- Sistema operativo Linux, preferentemente Ubuntu o Debian. Mi ejecución se efectuo enteramente en Debian 13.
- No es útil usar Google Colab por cuestiones de la interfaz gráfica.
- Se necesita Python 3.1 o superior, Git y un entorno virtual (venv).
- Tener Visual Studio Code instalado (opcional).



## Instalacion de los paquetes del sistema
Abra el terminal y ejecute:

en bash:
sudo apt update
sudo apt install git python3 python3-venv python3-pip libxcb-cursor0



## Obtencion del repositorio
Clone el repositorio en el directorio deseado (por ejemplo su directorio personal o uno dedicado a python):

en bash:
cd ~
git clone https://github.com/lautilopezzz1509-ops/graficaED
cd graficaED
ls

Si aparece VERSION1 en el listaado, cambiese a ella con:

en bash:
cd VERSION1



## Creacion del entorno virtual e instalacion de las librerias
Este paso se realiza una sola vez. Desde el directorio que contiene graficadora.py:

En bash:
python3 -m venv venv
source venv/bin/activate
pip install PySide6 numpy sympy matplotlib

Con el entorno virtual activo, el indicador de la terminal comienza con (venv).



## Ejecucion desde la terminal
Con el entorno virtual activo:

En bash:
python3 graficadora.py

Se abrira una ventana con un grafico 3D ya dibujado (la solucion de la actividad)



## Ejecucion desde Visual Studio Code
Abra Visual Studio Code
Luego:
1. Abra la terminal del programa con CTRL+| (la tecla a la izquierda del 1)
2. Active el entorno virtual y ejecute el programa:

En terminal integrada de VS Code:
source venv/bin/activate
python3 graficadora.py


