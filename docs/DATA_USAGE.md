# Procedencia y uso de los datos

El corpus de origen, CORPUS-TLOU-DIALOGUES, contiene 2.077 diálogos de The Last of Us e incorpora algunos de su segunda parte, según el README original. La atribución del corpus corresponde a Noemí Merayo, Rosalía Cotelo y Rocío Carratalá-Sáez (2026).

La licencia declarada para el corpus es [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): conservar la atribución, indicar modificaciones, usar el material con fines no comerciales y compartir las adaptaciones bajo la misma licencia. El texto legal completo se incluye en `LICENSE`.

Las particiones incluidas son una transformación del corpus para los experimentos: preparación de mensajes, normalización del texto y división estratificada conjunta por polaridad y emoción con semilla 42. No se han vuelto a generar durante esta exportación; se copian los archivos originales y se verifican sus hashes.

Las etiquetas de los mensajes `assistant` y la columna `TRUE_LABEL` son anotaciones de referencia. No son predicciones generadas por los modelos. Los datos de test se reservan para evaluación; no deben usarse como ejemplos de prompting ni para ajustar hiperparámetros.

La declaración de licencia del corpus no supone que las autoras sean titulares de todos los derechos sobre los diálogos del videojuego. No se concede una licencia adicional sobre el videojuego, sus marcas u otros materiales de terceros. Se conserva el alcance de la declaración original y no se presenta este paquete como autorizado por los titulares del videojuego.

Atribución sugerida: «CORPUS-TLOU-DIALOGUES, Noemí Merayo, Rosalía Cotelo y Rocío Carratalá-Sáez, 2026. CC BY-NC-SA 4.0. Particiones preparadas para experimentos de clasificación de emoción y polaridad».

El README de origen menciona un artículo enviado a revista, pero no aporta una referencia publicada ni DOI. No se añade una referencia bibliográfica inventada; puede completarse cuando exista una referencia verificada.
