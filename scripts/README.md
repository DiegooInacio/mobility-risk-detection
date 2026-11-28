# Scripts

## Avaliação complementar com fotos de smartphone

Use `fotos/smartphone-avaliacao/` para guardar as fotos novas e uma cópia de
`experiments/smartphone-anotacoes.csv` com o nome `anotacoes.csv`. A planilha
propõe 20 fotos em dois ambientes. Em cada ambiente, são três com cadeira
central, três com cadeira lateral, duas sem cadeira e duas com cadeira ao fundo.
Fotografe com a câmera principal em 1×, mantendo altura e inclinação semelhantes.

Defina o alvo antes de rodar a POC. O alvo é uma cadeira na direção frontal
pretendida, inclusive ao fundo se estiver nessa direção. Prepare as cenas com
no máximo uma cadeira que deva gerar alerta. Em `alvo_frontal`, preencha
`sim` ou `nao` e atualize os nomes dos arquivos conforme necessário.
Quando houver alvo, anote a menor caixa que envolve a parte visível da
cadeira com `left,top,right,bottom` em pixels na imagem orientada como aparece
na tela. O limite direito e inferior são exclusivos. Deixe as coordenadas
vazias quando não houver alvo.

```bash
python scripts/evaluate_smartphone.py --check
python scripts/evaluate_smartphone.py
```

A execução usa YOLO11n-seg e a regra de ocupação com os mesmos limiares do
NYU. A localização manual é avaliada pela interseção sobre união (IoU) entre
caixas, com limiar de 0,50. No NYU, o pareamento foi entre máscaras. Os dois
resultados devem ser interpretados de acordo com suas respectivas anotações.
O script grava decisões, resumo e imagens marcadas em
`outputs/smartphone-avaliacao/`. Verde indica o alvo manual, amarelo delimita
a região frontal e vermelho destaca a previsão que acionou o alerta.
Havendo mais de um alerta, no máximo um é associado ao alvo.
Para repetir, escolha uma pasta nova com `--output`.

## Preparar o lote piloto do NYU Depth V2

Com o [arquivo rotulado oficial](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
em `outputs/datasets/nyu-depth-v2/nyu_depth_v2_labeled.mat`, execute na raiz:

```bash
python -m pip install -e '.[nyu]'
python scripts/prepare_nyu.py
```

O piloto fica em `outputs/datasets/nyu-depth-v2/pilot/`. São 40 imagens para
desenvolvimento e 60 reservadas para avaliação, com uma imagem por cena e semente
2026. Essa é uma divisão própria do piloto. O manifesto registra a divisão, os
identificadores originais (base 1), os nomes de classes e o SHA-256 do arquivo
de origem. Para repetir, use outro destino com `--output`. O script também
aceita `--source`, `--development`, `--evaluation` e `--seed`.

Cada pasta `frame-XXXX` contém `rgb.png`, `depth_raw_m.npy` em metros,
`depth_valid.npy`, `labels.npy` e `instances.npy`. Use o par de classe e
instância ao recuperar a máscara anotada de um objeto. O índice 0 em
`labels.npy` indica pixel sem rótulo.

Para comparar abordagens, use o mesmo RGB e as mesmas instâncias previstas.
Comece por cadeiras, mapeando os rótulos NYU para a classe correspondente do
segmentador. Use as máscaras anotadas para conferir reconhecimento e posição.
Compare o erro de profundidade apenas em pixels válidos do Kinect. Se houver
cobertura suficiente, compare também a profundidade mediana da mesma região
anotada, com o limiar de proximidade fixado no desenvolvimento.

Fixe critérios, mapeamento e parâmetros nas 40 imagens de desenvolvimento.
Nas 60 reservadas, compare ocupação, atenção e a regra por objetos com
profundidade para os alvos definidos. Registre os inconclusivos e conte os
alertas por alvo antes de resumir os resultados. A proximidade e a ocupação
exigem referências próprias. O dataset anota objetos e profundidade, enquanto
o julgamento sobre trajetória e utilidade do alerta exige um protocolo
separado. As fotos de smartphone complementam essa avaliação.

Para verificar a cobertura das anotações nas 40 imagens de desenvolvimento:

```bash
python scripts/audit_nyu.py
```

O script grava `development-audit.csv` no piloto com uma linha por foto e
os detalhes de cada instância anotada como `chair`. Nesta triagem, uma cadeira
frontal satisfaz os critérios espaciais atuais aplicados à máscara anotada.
O critério inicial de proximidade exige que pelo menos 10% dos pixels da cadeira
na região frontal estejam a até 2 m de profundidade. O script calcula os
limites possíveis dessa proporção considerando os pixels sem medição válida.
Quando esses limites cruzam o limiar, a proximidade fica indeterminada.
Essa triagem usa as anotações e serve para dimensionar a amostra antes da
comparação dos modelos.

Com as dependências `.[objects]` instaladas, rode a comparação no grupo de
desenvolvimento:

```bash
python scripts/evaluate_nyu.py --device cpu
```

O script carrega os dois modelos uma vez e usa o RGB de cada quadro nas
inferências. Reutiliza as mesmas máscaras previstas da classe `chair` em
ocupação, atenção (margem de 15%) e objetos com profundidade (limite estimado
de 2 m). Para localizar instâncias anotadas, associa as máscaras um a um pela
maior interseção sobre união (IoU), com mínimo de 0,50 e confiança de 0,35.

Em `development-comparison/`, `decisions.csv` traz os resultados por foto,
`chairs.csv` traz a localização e os alertas por cadeira anotada, e
`summary.json` reúne as contagens e os erros de profundidade. O erro é
calculado em metros, sem ajuste de escala, usando os pixels com medição válida
na região frontal das máscaras anotadas. Valores de viés positivos indicam
superestimação da profundidade. As imagens em `examples/` mostram casos
frontais e diferenças na quantidade de alertas entre as duas regras espaciais.
Para repetir a execução, use um novo `--output`.

Depois de fixar os critérios no desenvolvimento, execute o mesmo comparador
nas 60 imagens reservadas:

```bash
python scripts/evaluate_nyu.py --split evaluation --device cpu
```

Os relatórios e exemplos dessa execução ficam em
`outputs/datasets/nyu-depth-v2/evaluation-comparison/`. Compare a identificação
da cadeira anotada em `chairs.csv` e os alertas por foto em `decisions.csv`.
O primeiro exige correspondência da máscara com a anotação. O segundo indica
se houve alerta na cena. Os casos inconclusivos e as referências de profundidade
indeterminadas têm categorias próprias.

## Comparar margens ao redor das caixas

```bash
python scripts/compare_attention.py
```

Usa as máscaras salvas para comparar `occupancy` com caixas expandidas em 0%,
15% e 30% por lado. Produz 44 análises das 11 imagens em
`outputs/comparacao-atencao/`, com CSV, overlays, regiões de atenção, máscaras dos
objetos, relatórios e snapshot do código. Não executa modelos nem lê profundidade.

`--margins 0 0.15 0.30` permite especificar margens distintas entre 0 e 1.
`--collection`, `--instances-dir` e `--output` configuram as pastas. Use um destino
novo para repetir; arquivos da comparação anterior são preservados.
Os resultados descrevem sobreposição na imagem, não chegada do usuário a uma zona
física ou distância. Veja `experiments/comparacao-atencao.md`.

## Relatório de ocupação frontal

```bash
python -m pip install -e '.[report]'
python scripts/generate_occupancy_report.py
```

Gera `documentation/relatorio-poc-ocupacao-frontal.pdf`, em A4 e preto e branco,
como complemento aos relatórios anteriores. Usa os dados em
`outputs/comparacao-ocupacao/` e as referências em `outputs/comparacao-objetos/`,
além das fotos. Não executa modelos. Inclui resultados nas 11 imagens, evidências
visuais, limitações e questões para discutir antes de uma nova coleta.

## Comparar ocupação frontal sem profundidade

```bash
python scripts/compare_occupancy.py
```

Avalia `occupancy` nas 11 fotos usando as mesmas máscaras da comparação anterior.
O script lê fotos, cache de instâncias e CSV de referência; não lê nem estima
profundidade. Gera 11 resultados novos de ocupação, imagens marcadas, hashes e
snapshot do código em `outputs/comparacao-ocupacao/`. O CSV combina esses resultados
com as 66 referências históricas; não representa 77 novos exemplos ou inferências.

Opções: `--collection`, `--instances-dir`, `--reference` e `--output`. Os perfis de
referência devem conter metric/objects/hybrid em 2 m e 3 m por imagem. O destino
deve ser novo. Para repetir:

```bash
python scripts/compare_occupancy.py --output outputs/comparacao-ocupacao-repeticao
```

Sem cache, a aplicação pode analisar uma foto diretamente com
`mobility-risk foto.jpeg --rule occupancy --output outputs/ocupacao-foto`, usando
apenas o segmentador. A saída descreve ocupação da imagem, não proximidade física.

## Relatório consolidado da etapa métrica e de segmentação

```bash
python -m pip install -e '.[report]'
python scripts/generate_progress_report.py
```

Gera `documentation/relatorio-poc-profundidade-metrica-e-segmentacao.pdf` no mesmo
padrão A4 em preto e branco do relatório anterior, preservado separadamente.
Consolida as 11 imagens e os experimentos posteriores ao commit `e101bda`.
Depende das saídas em `outputs/coleta02/baseline/`, `outputs/comparacao-largura/`
e `outputs/comparacao-objetos/`, além das fotos originais. A geração não executa
os modelos. O conteúdo descreve esta etapa específica; novas coletas e
conclusões exigem revisão do texto.

## Comparar segmentação de instâncias e geometria

```bash
python -m pip install -e '.[objects]'
python scripts/compare_objects.py
```

Reutiliza os mapas métricos do manifesto
`experiments/coleta-comparacao-largura.json`. Compara regras `metric`, `objects` e
`hybrid`, cada uma com distâncias máximas de 2 m e 3 m. Os demais critérios são
fixos. Faz uma inferência de YOLO11n-seg por foto e reutiliza suas máscaras nas
outras configurações. Não faz nova inferência de profundidade.

Salva relatórios, overlays, instâncias, CSV, hashes e código em
`outputs/comparacao-objetos/`. Use `--output` novo para repetir; destinos não vazios
são recusados. `--collection`, `--segment-model`, `--device` e `--instances-dir`
configuram entradas. `--instances-dir` procura `<nome>/instances.npz` e seu
metadado, validando o hash da foto; as instâncias ausentes são geradas.

Resultados sem objeto reconhecido com confiança suficiente ficam inconclusivos
no ramo por objetos. O modo híbrido preserva os alertas geométricos, incluindo
paredes sem classe reconhecida. Não se calcula acurácia nem se escolhe uma
configuração melhor automaticamente. Veja `experiments/comparacao-objetos.md`.

## Comparar área e largura ocupada

```bash
python scripts/evaluate_collection.py \
  --collection experiments/coleta-comparacao-largura.json \
  --profiles experiments/perfis-largura.json \
  --output outputs/comparacao-largura
```

Aplica seis perfis às mesmas 11 imagens: área de 5%, área de 3% e suporte por
largura, cada um com distância máxima de 2 m e de 3 m. Os caminhos explícitos
`depth_map` no manifesto permitem reunir mapas de coletas diferentes. A análise
não faz nova inferência nem muda o padrão da aplicação. O CSV agora inclui o
grupo de origem, o modo de decisão e os diagnósticos de área e largura.

## Segunda coleta e comparação de configurações

```bash
python scripts/evaluate_collection.py
```

Lê `experiments/coleta02.json` e os mapas métricos existentes em
`outputs/coleta02/baseline/<nome>/depth.npy`. Compara limites de distância de 2 m,
2,5 m e 3 m, mantendo os demais critérios fixos. Não executa o modelo. Gera CSV,
artefatos por perfil e um registro com hashes das entradas e cópia do código em
`outputs/coleta02/comparacao/`. Destino não vazio é recusado para preservar os
resultados; use `--output` com pasta nova para repetir. `--collection` e `--maps-dir`
permitem escolher outra coleta e seus mapas.

`--profiles caminho/perfis.json` aceita, por exemplo,
`{"referencia": {}, "alcance-3m": {"max_distance_m": 3.0}}`. Os parâmetros são os
de `MetricConfig` e cada perfil é aplicado a todas as imagens, sem ajuste individual.
Os testes são exploratórios; o script não atribui acurácia nem seleciona o melhor
perfil automaticamente. Veja `experiments/coleta02-resultados.md`.

## Comparar profundidade métrica com as regras anteriores

```bash
python scripts/compare_metric.py
```

Executa o modelo métrico indoor nas fotos já presentes na comparação em
`outputs/diagnostico/` e reúne resultados em `outputs/metric/summary.csv`. Não
substitui os mapas relativos. A configuração fica fixa em 2 m de profundidade
máxima, diferença mínima de 0,30 m em relação ao chão, componentes de ao menos 1%
da ROI e área final de ao menos 5%. Esses limites ainda não foram calibrados.

Para repetir a análise dos mapas métricos salvos, use `--reuse-maps`; apenas mapas
faltantes exigem inferência. `--images-dir`, `--baseline-dir`, `--output` e
`--device` configuram as pastas e o dispositivo. Os tempos incluem carregamento
do modelo por foto e não devem ser usados como medida de FPS.

## Gerar relatório em PDF

```bash
python -m pip install -e '.[report]'
python scripts/generate_poc_report.py
```

Gera `documentation/relatorio-poc-comparacao-regras.pdf` em A4, com texto e tabelas
em preto e branco e fotos em tons de cinza. As marcações dos candidatos aparecem
como hachuras. Requer os resultados da comparação inicial em
`outputs/diagnostico/`, as cinco fotos e suas máscaras. O relatório descreve essa
coleta específica; novas coletas exigem revisão do texto e das conclusões.

## Comparar regras com mapas existentes

Na raiz do projeto, com a `.venv` ativa:

```bash
python scripts/compare_rules.py
```

Compara `lateral` e `floor`, cada uma com proximidade `0.60` e `0.20`, sem executar
o modelo. A entrada é `outputs/comparacao/*/original/depth.npy` e a foto com mesmo
nome em `fotos/`. O destino é `outputs/diagnostico/`, com um `summary.csv` e os
artefatos de cada configuração. Falha explicitamente se faltar mapa ou houver
foto ausente/ambígua. Não atribui rótulos reais nem calcula acurácia automaticamente.

As opções `--images-dir`, `--maps-dir` e `--output` permitem mudar as pastas.

Esta pasta será destinada a scripts auxiliares utilizados durante o desenvolvimento do projeto.

Alguns exemplos:

- preparação e organização de datasets;
- redimensionamento e conversão de imagens;
- geração de mapas de profundidade;
- execução de testes em lote;
- conversão de modelos;
- exportação para ONNX ou outros formatos;
- geração de métricas e resultados experimentais.

Os scripts desta pasta não fazem parte diretamente da aplicação final, mas auxiliam no processo de desenvolvimento e avaliação.
