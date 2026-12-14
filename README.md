# Detecção de desalinhamento carpal em radiografia de punho

Isabela de Avellar Meireles, Universidade Veiga de Almeida.

Rede convolucional que localiza onze pontos anatômicos no punho e, a partir
deles, calcula medidas adimensionais de alinhamento carpal. A rede não aprende
diagnóstico, aprende anatomia; o diagnóstico sai depois, por aritmética sobre
os pontos, contra limiares tirados de uma amostra sem patologia e da
literatura ortopédica.

## Motivação/Objetivo

A dissociação escafolunar é a instabilidade carpal mais comum e a mais fácil
de passar batido numa radiografia de urgência. O sinal clássico, o alargamento
do espaço entre escafoide e semilunar (sinal de Terry Thomas), é descrito em
milímetros, com corte em 3 mm. Esse corte depende de calibração: só se mede
milímetro quando o arquivo traz o espaçamento de pixel, e a maior parte das
radiografias que circulam em PNG ou JPEG não traz.

O objetivo do projeto é medir o alinhamento carpal sem depender de calibração.
Todas as medidas são razões sobre o comprimento do capitato, que está na mesma
imagem e sofre a mesma ampliação. A medida vira um número adimensional, que
pode ser comparado entre aparelhos, entre serviços e entre datasets. É o que
separa este trabalho de Hendrix et al. (2023) e Keller et al. (2023), os dois
trabalhos publicados mais próximos, que reportam distância em milímetros e
precisam do DICOM original.

O alvo é um sistema que receba uma radiografia PA de punho e devolva, de forma
reprodutível, as cinco medidas e a classificação de cada uma contra o seu
limiar.

## Descrição do Dataset

### Descrição dos dados

Duas fontes públicas:

**GRAZPEDWRI-DX** (Nagy et al., 2022), 20.327 radiografias de punho de 6.091
pacientes do Hospital Universitário de Graz, em PNG de 8 bits, com metadados
por imagem: idade, lateralidade, projeção, presença de gesso ou material
metálico e espaçamento de pixel. O espaçamento permite converter as razões em
milímetros para comparação com a literatura. É a fonte da amostra de
referência.

**MURA** (Rajpurkar et al., 2017), estudo de punho do conjunto de Stanford,
rotulado em normal e anormal no nível do estudo, sem o tipo de lesão e sem
calibração. Entra no projeto para treino e para avaliar transferência de
domínio, nunca na definição dos limiares, porque o rótulo não distingue
desalinhamento carpal de fratura ou artrose.

**Série de casos.** Cinco punhos com dissociação escafolunar confirmada,
retirados de atlas e artigos de acesso aberto, marcados com o mesmo protocolo.
Servem como positivos de referência enquanto a leitura cega do MURA por
ortopedista está em curso.

Anotação: 302 radiografias no lote, marcadas à mão em onze pontos anatômicos
por uma única anotadora, seguindo o protocolo de marcação do projeto. Dessas,
299 ficaram com geometria completa e plausível. Trinta foram remarcadas às
cegas, semanas depois, para medir a repetibilidade da própria anotadora, que é
o piso de erro contra o qual o modelo é comparado.

### Etapas de preparação dos dados ou pré-processamento

Feito uma vez, na montagem do lote:

1. Filtro de inclusão no GRAZPEDWRI: projeção PA, idade igual ou maior que 16
   anos, sem gesso e sem material metálico. Esqueleto imaturo e gesso mudam a
   geometria do carpo e tirariam a amostra de referência do lugar.
2. Equalização de contraste entre os percentis 1 e 99 de cada imagem.
3. Espelhamento horizontal dos punhos esquerdos, para que toda a amostra fique
   com a mesma lateralidade. Quatro dos onze pontos distinguem o lado radial do
   ulnar, então lateralidade misturada confundiria a rede.
4. Gravação em PNG de 8 bits em tom de cinza, com uma chave (`chave.csv`)
   ligando cada arquivo ao paciente, à idade, à lateralidade, ao espaçamento de
   pixel e à origem.

Feito a cada leitura, em `carpo.carrega_imagem`: redimensionamento para
384 x 384 e divisão por 255. Esse redimensionamento é anisotrópico, e razão não
sobrevive a ele, então nenhuma medida é calculada nesse espaço: os pontos
previstos voltam ao espaço do original antes de virar razão. A função
`carpo.medir` existe para tornar esse caminho o único possível.

Aumento de dados durante o treino, aplicado com a mesma matriz afim na imagem e
nos pontos: rotação de mais ou menos 12 graus, escala de 0,70 a 1,35 e
translação de até 8% do lado. Sem espelhamento, pelo motivo do item 3.

### Link para a versão disponibilizada do dataset

* GRAZPEDWRI-DX: https://www.kaggle.com/datasets/jasonroggy/grazpedwri-dx
* MURA: https://stanfordmlgroup.github.io/competitions/mura/
* Lote anotado deste projeto (imagens preparadas, `chave.csv`, pontos em JSON e
  modelo treinado): **COLAR AQUI O LINK DO DRIVE OU DO RELEASE**

A pasta de dados deve ter esta estrutura, e o caminho dela vai na variável de
ambiente `CARPO_RAIZ` (no Colab, o padrão `/content/drive/MyDrive` já serve):

```
CARPO_RAIZ/
  para_anotar/            302 PNGs preparados + chave.csv
  pontos6_carpo.json      6 pontos por imagem (marcação original)
  pontos_arco.json        5 pontos do arco de Gilula
  pontos11_v2.json        11 pontos, protocolo v2 (opcional, tem prioridade)
  pontos_casos_positivos.json
  chave_repet_isa.json    30 remarcações às cegas: código -> arquivo
  pontos11_repet_isa.json 30 remarcações às cegas: pontos
  val11.npy               divisão fixa de validação
  heatmap11_aug.keras     modelo treinado
```

## Modelo de aprendizado de máquina

### Formalização matemática

O problema é regressão de mapas de calor, não classificação de imagem.

Seja `x` a radiografia em tom de cinza, redimensionada para `L x L` com
`L = 384`, e sejam `p_1, ..., p_11` os pontos anatômicos anotados, em pixels
dessa entrada. A rede é uma função

```
f_θ : [0,1]^(L x L)  ->  [0,1]^(S x S x 11),   S = 144
```

que devolve um mapa por ponto. O alvo de treino de cada ponto é uma gaussiana
centrada nele, no referencial do mapa:

```
H_k(u,v) = exp( -( (u - p_kx/e)² + (v - p_ky/e)² ) / (2σ²) ),   e = L/S,  σ = 3
```

A perda é o erro quadrático médio entre os onze mapas previstos e os alvos:

```
J(θ) = (1/(N·S²·11)) · Σ_i Σ_k || f_θ(x_i)_k - H_k^(i) ||²
```

Na inferência, cada ponto sai do mapa pelo máximo seguido do centroide de uma
janela 5 x 5 em torno dele, multiplicado por `e` para voltar à escala da
entrada. O valor do máximo é usado como confiança do ponto. Os pontos voltam ao
espaço do original pela razão de redimensionamento, e só então viram medidas.

Com `C` o comprimento do capitato, `u` o seu versor, `R` o raio e `d_j` as
distâncias ao centro do círculo ajustado por mínimos quadrados (Kåsa) aos cinco
cantos do arco proximal de Gilula, as cinco medidas são:

```
C            = ||p_4 - p_3||
pires        = |(p_5 - p_6) · u| / C          altura do carpo sobre o capitato
sl           = ||p_1 - p_2|| / C              espaço escafolunar sobre o capitato
residuo_arco = max_j |d_j - R| / R            quebra do arco de Gilula
degrau_sl    = |d_2 - d_3| / R                degrau escafolunar no arco
degrau_lt    = |d_4 - d_5| / R                degrau lunopiramidal no arco
```

Todas são razões, logo invariantes à ampliação e dispensam calibração. A
classificação de cada medida é um indicador contra o seu limiar:

```
ŷ_m = 1[ m(x) > τ_m ]
```

com `τ_m` no percentil 95 da amostra de referência para as medidas novas e, para
o índice de Pires, a faixa publicada de 1,46 a 1,67 (Pires Neto, Albertoni e
Faloppa, 1997, 600 punhos).

Duas salvaguardas antes de qualquer medida ser usada. O portão de confiança:
cada medida só é aceita se a confiança mínima entre os pontos que ela usa chega
a 0,30, de modo que a rede rejeita a medida em vez de inventar um valor. E o
filtro de plausibilidade, que descarta geometria fisicamente impossível.

### Método de validação

Divisão fixa por imagem, gravada em `val11.npy` para que todos os experimentos
comparem exatamente o mesmo conjunto: 237 radiografias para treino e 62 para
validação. Cada paciente aparece uma única vez no lote, então não há vazamento
entre as partições. O treino usa `ModelCheckpoint` pela perda de validação,
`ReduceLROnPlateau` e `EarlyStopping` com restauração dos melhores pesos.

A série de casos positivos funciona como conjunto de teste externo: não entra no
treino, não entra na definição dos limiares e vem de outra distribuição de
aparelhos e de contraste.

Além disso, a referência também foi medida: as 30 remarcações às cegas dão a
variação da própria anotadora. É esse o piso do erro, não zero.

### Medidas de desempenho

1. **Erro de localização**, em pixels da entrada: mediana e percentil 90 da
   distância euclidiana entre ponto previsto e ponto anotado.
2. **Erro de cada medida**, em unidades adimensionais, mediana e percentil 90,
   calculado só nas imagens aprovadas pelo portão de confiança.
3. **Erro do espaço escafolunar em milímetros**, nas imagens com espaçamento de
   pixel, para permitir comparação direta com a literatura.
4. **Razão modelo sobre humano** no percentil 90 de cada medida, e o erro como
   fração do limiar da medida. Acima de 100% do limiar a medida não classifica:
   o erro cobre a faixa inteira.
5. **Sensibilidade e especificidade** da medida escafolunar na série de casos
   contra a amostra de referência, e a margem de separação entre o menor
   positivo e o maior valor sem patologia.

## Avaliação

### Amostras usadas para treinamento, validação e teste

| Partição | n | Origem |
|---|---|---|
| Treino | 237 | GRAZPEDWRI e MURA anotados |
| Validação | 62 | mesma divisão fixa em todos os experimentos |
| Referência normativa | 235 | só GRAZPEDWRI, critério de inclusão explícito |
| Repetibilidade | 30 | remarcadas às cegas pela mesma anotadora |
| Teste externo | 5 | casos publicados de dissociação escafolunar |

### Medidas de desempenho

Resultados da execução de referência, com o modelo treinado com aumento de
dados. Reproduzíveis rodando `demonstracao.ipynb`.

**Localização.** Erro mediano de 2,98 pixels da entrada de 384, percentil 90 de
6,83. Por banco: 2,92 no GRAZPEDWRI (n = 49) e 3,35 no MURA (n = 13), o que
mostra que a transferência de domínio custa pouco.

**Espaço escafolunar em milímetros.** Erro médio absoluto de 0,79 mm, mediana de
0,67 mm (n = 49). É menos de um terço do corte clínico de 3 mm.

**Erro por medida contra a anotadora**, percentil 90:

| Medida | Anotadora | Modelo | Razão |
|---|---|---|---|
| degrau_sl | 0,0350 | 0,0357 | 1,02 |
| residuo_arco | 0,0207 | 0,0213 | 1,03 |
| sl_sobre_capitato | 0,0547 | 0,0678 | 1,24 |
| degrau_lt | 0,0158 | 0,0280 | 1,77 |
| pires | 0,0896 | 0,1756 | 1,96 |

Nas três primeiras o modelo empata com a anotadora ou chega perto. Nas duas
últimas ele perde, e o índice de Pires é o caso mais claro: o erro do modelo
cobre quase toda a faixa normal de 1,46 a 1,67, então essa medida, hoje, não
classifica sozinha.

**Amostra de referência.** 235 punhos. Índice de Pires com mediana de 1,5943 e
200 dos 235 (85%) dentro da faixa publicada, o que valida tanto o protocolo de
marcação quanto a amostra. Medida escafolunar com mediana de 0,0724, percentil
95 de 0,1401 e máximo de 0,1834.

**Série de casos.** Os cinco positivos deram 0,2473, 0,2709, 0,3016, 0,3398 e
0,4348. Sensibilidade de 5/5 nos dois cortes testados. Especificidade de 223/235
(94,9%) no percentil 95 e de 235/235 no corte pelo máximo normal. O menor
positivo fica 34,9% acima do maior punho sem patologia, ou seja, não há
sobreposição entre os dois grupos; usando a pior das leituras repetidas de cada
caso a margem ainda é de 29,4%. A mediana dos positivos é 4,17 vezes a mediana
dos normais.

**Efeito do aumento de dados.** Sem aumento: 3,54 pixels e 0,76 mm (n = 46). Com
aumento: 2,98 pixels e 0,79 mm (n = 49). O ganho do aumento é 16% na localização
e três imagens a mais aprovadas pelo portão de confiança, não um erro de medida
menor.

## Conclusão

O sistema mede alinhamento carpal sem calibração e com erro comparável ao de uma
anotadora humana em três das cinco medidas. A medida escafolunar adimensional
separa completamente os cinco casos publicados de dissociação dos 235 punhos sem
patologia, com margem de 34,9% e sem nenhum falso negativo, usando um corte que
foi derivado só da amostra negativa, nunca dos positivos.

A contribuição é metodológica: trocar milímetro por razão sobre o capitato torna
a medida comparável entre aparelhos e aplicável a imagens sem DICOM, que é a
situação da maior parte dos dados públicos de radiografia. O preço é que o corte
passa a ser relativo e precisa ser estabelecido numa amostra normativa, o que
este trabalho fez em 235 punhos.

Os limites são três e nenhum é pequeno. A série de casos tem cinco punhos e vem
de imagens publicadas, com contraste e resolução diferentes das do dataset de
referência, o que favorece artificialmente a separação. A amostra normativa é de
adolescentes e adultos jovens triados por critério radiográfico, não por exame
clínico, então "sem patologia" aqui quer dizer "sem sinal radiográfico de
inclusão", não "punho confirmadamente normal". E o desfecho continua sendo a
medida, não o diagnóstico: a comparação contra laudo ou artroscopia depende da
leitura cega do MURA que está em curso com o ortopedista do HUAP, e é ela que
transforma este trabalho num estudo de acurácia diagnóstica.

O índice de Pires, do jeito que está, não serve para classificar: o erro do
modelo consome quase toda a faixa normal. Ou os pontos 5 e 6 ganham um protocolo
de marcação mais restrito, ou a medida sai do conjunto.

## Como executar

```bash
git clone <url-do-repositorio>
cd desalinhamento-carpal
pip install -r requirements.txt
export CARPO_RAIZ=/caminho/para/os/dados    # no Colab não precisa
jupyter notebook demonstracao.ipynb
```

No Colab, abra `demonstracao.ipynb`, escolha um ambiente com GPU e rode as
células em ordem. Com `TREINAR = False` na seção 3.1 o notebook usa o modelo já
treinado e termina em poucos minutos; com `TREINAR = True` ele treina do zero,
o que leva de 20 a 40 minutos.

## Arquivos

* `demonstracao.ipynb`: notebook de demonstração, nas seções pedidas.
* `carpo.py`: todo o projeto em um módulo. Leitura de imagem e de anotações,
  conversão entre espaços, ajuste de círculo, as cinco medidas, portão de
  confiança, limiares e classificação.
* `requirements.txt`: versões usadas.

## Referências

Pires Neto PJ, Albertoni WM, Faloppa F. Índice carpal: estudo em 600 punhos
normais. Revista Brasileira de Ortopedia, 1997;32(2):140-144.

Gilula LA. Carpal injuries: analytic approach and case exercises. American
Journal of Roentgenology, 1979;133(3):503-517.

Nagy E, Janisch M, Hržić F, Sorantin E, Tschauner S. A pediatric wrist trauma
X-ray dataset (GRAZPEDWRI-DX) for machine learning. Scientific Data,
2022;9:222.

Rajpurkar P, Irvin J, Bagul A, et al. MURA: large dataset for abnormality
detection in musculoskeletal radiographs. arXiv:1712.06957, 2017.

Keller G, Rachunek K, Springer F, Kraus M. Evaluation of a newly designed deep
learning-based algorithm for automated assessment of scapholunate distance in
wrist radiography as a surrogate parameter for scapholunate ligament
disruption. La Radiologia Medica, 2023;128:1535-1541.

Hendrix N, Hendrix W, van Dijke K, et al. Musculoskeletal radiologist-level
performance by using deep learning for detection of scaphoid fractures on
conventional multi-view radiographs. European Radiology, 2023.
