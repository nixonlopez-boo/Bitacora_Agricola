import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel


class PaqueteEntradaPrediccion(BaseModel):
    modelo: str
    valores: list[float]


class PaqueteSalidaPrediccion(BaseModel):
    modelo: str
    clase_predicha: int | str


class LoteConColumnas(list):
    def __init__(self, filas: list[list[float]], columnas: list[str]) -> None:
        super().__init__(filas)
        self.columns = columnas


@dataclass(frozen=True)
class ContextoServicio:
    carpeta_raiz: Path
    archivos_modelo: dict[str, str]
    total_campos: int = 7


class CatalogoClasificadores:
    def __init__(self, contexto: ContextoServicio) -> None:
        self._contexto = contexto
        self._modelos = self._cargar_todos()

    def _ruta_modelo(self, archivo: str) -> Path:
        return self._contexto.carpeta_raiz / archivo

    def _abrir_pickle(self, archivo: str) -> Any:
        destino = self._ruta_modelo(archivo)
        if not destino.exists():
            raise FileNotFoundError(
                f"No se encontró el archivo del clasificador: {destino}"
            )
        with destino.open("rb") as manejador:
            return pickle.load(manejador)

    def _cargar_todos(self) -> dict[str, Any]:
        return {
            etiqueta: self._abrir_pickle(archivo)
            for etiqueta, archivo in self._contexto.archivos_modelo.items()
        }

    def disponibles(self) -> list[str]:
        return list(self._modelos.keys())

    def _validar_modelo(self, nombre_modelo: str) -> None:
        if nombre_modelo in self._modelos:
            return
        raise HTTPException(
            status_code=400,
            detail=(
                f"El modelo '{nombre_modelo}' no existe. "
                f"Modelos disponibles: {self.disponibles()}"
            ),
        )

    def _validar_vector(self, mediciones: list[float]) -> None:
        total_recibido = len(mediciones)
        if total_recibido == self._contexto.total_campos:
            return
        raise HTTPException(
            status_code=422,
            detail=(
                f"Se esperaban {self._contexto.total_campos} características, "
                f"pero se recibieron {total_recibido}"
            ),
        )

    def _preparar_lote(
        self, estimador: Any, mediciones: list[float]
    ) -> list[list[float]]:
        lote = [mediciones]
        if not hasattr(estimador, "feature_names_in_"):
            return lote

        columnas = [str(columna) for columna in estimador.feature_names_in_]
        return LoteConColumnas(lote, columnas)

    def clasificar(self, nombre_modelo: str, mediciones: list[float]) -> int | str:
        self._validar_modelo(nombre_modelo)
        self._validar_vector(mediciones)

        estimador = self._modelos[nombre_modelo]
        lote = self._preparar_lote(estimador, mediciones)
        prediccion = estimador.predict(lote)[0]

        if hasattr(estimador, "prediccion_proba"):
            _ = estimador.predict_proba(lote)[0].tolist()

        return prediccion

    @property
    def modelos(self) -> dict[str, Any]:
        return self._modelos


def crear_aplicacion() -> FastAPI:
    instancia = FastAPI(title="API Clasificador de Cosechas")
    instancia.add_middleware(
        CORSMiddleware,
        allow_origins=["https://bitacora-agricola.onrender.com"],
        allow_methods=["POST", "GET"],
        allow_headers=["*"],
    )
    return instancia


entorno = ContextoServicio(
    carpeta_raiz=Path(__file__).parent,
    archivos_modelo={
        "svm": "svm.pkl",
        "random_forest": "randomforest.pkl",
    },
)
motor_prediccion = CatalogoClasificadores(entorno)
plataforma = crear_aplicacion()


@plataforma.get("/")
async def mostrar_portada() -> FileResponse:
    return FileResponse(entorno.carpeta_raiz / "index.html")


@plataforma.post("/prediccion", response_model=PaqueteSalidaPrediccion)
async def procesar_prediccion(
    carga: PaqueteEntradaPrediccion,
) -> PaqueteSalidaPrediccion:
    resultado = motor_prediccion.clasificar(carga.modelo, carga.valores)
    return PaqueteSalidaPrediccion(
        modelo=carga.modelo,
        clase_predicha=resultado,
    )


def cargar_clasificador(nombre_archivo: str) -> Any:
    return motor_prediccion._abrir_pickle(nombre_archivo)
