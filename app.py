import io
from pathlib import Path
import httpx
import numpy as np
import polars as pl
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_widget

# ==============================================================================
# CONFIGURAÇÕES E PALETA DE 3 TONS (BASE AZUL + COMPLEMENTAR AZUL + DESTAQUE)
# ==============================================================================
COLAB_DIR = Path("/content/data")
DATA_DIR = COLAB_DIR if COLAB_DIR.exists() else Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SALARIO_MINIMO_BASE = 1518.0

COR_BASE = "#0F2C59"         # Tom 1: Azul Marinho Profundo (Base)
COR_COMPLEMENTAR = "#2563EB" # Tom 2: Azul Cobalto (Complementar)
COR_DESTAQUE = "#E86F2C"     # Tom 3: Âmbar Queimado (Destaque)

PONTOS_MEDIOS_7531 = {
    "Até o P5": 2.5,
    "Maior que o P5 até o P10": 7.5,
    "Maior que o P10 até o P20": 15.0,
    "Maior que o P20 até o P30": 25.0,
    "Maior que o P30 até o P40": 35.0,
    "Maior que o P40 até o P50": 45.0,
    "Maior que o P50 até o P60": 55.0,
    "Maior que o P60 até o P70": 65.0,
    "Maior que o P70 até o P80": 75.0,
    "Maior que o P80 até o P90": 85.0,
    "Maior que o P90 até o P95": 92.5,
    "Maior que o P95 até o P99": 97.0,
    "Maior que o P99": 99.5,
}

# Escala harmonizada nos 3 tons (faixas até 1 SM em âmbar; acima de 1 SM em azul)
FAIXAS_8 = [
    ("1. Até 1/4 SM (até R$ 380)", "#9A3412"),
    ("2. 1/4 a 1/2 SM (R$ 380 – 759)", "#E86F2C"),
    ("3. 1/2 a 1 SM (R$ 759 – 1.518)", "#FDBA74"),
    ("4. 1 a 2 SM (R$ 1.518 – 3.036)", "#93C5FD"),
    ("5. 2 a 3 SM (R$ 3.036 – 4.554)", "#60A5FA"),
    ("6. 3 a 5 SM (R$ 4.554 – 7.590)", "#2563EB"),
    ("7. 5 a 10 SM (R$ 7.590 – 15.180)", "#1E40AF"),
    ("8. Mais de 10 SM (> R$ 15.180)", "#0F2C59"),
]

FAIXAS_ATE_1SM = [
    "1. Até 1/4 SM (até R$ 380)",
    "2. 1/4 a 1/2 SM (R$ 380 – 759)",
    "3. 1/2 a 1 SM (R$ 759 – 1.518)",
]

MAPA_ESTRATOS_BOLO = pl.DataFrame(
    {
        "estrato": list(PONTOS_MEDIOS_7531.keys()),
        "peso_pop": [5.0, 5.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 5.0, 4.0, 1.0],
        "grupo_bolo": [
            "50% mais pobres", "50% mais pobres", "50% mais pobres",
            "50% mais pobres", "50% mais pobres", "50% mais pobres",
            "40% intermediários", "40% intermediários", "40% intermediários", "40% intermediários",
            "10% mais ricos", "10% mais ricos", "10% mais ricos",
        ],
    }
)

MAPA_REGIAO = {"1": "Norte", "2": "Nordeste", "3": "Sudeste", "4": "Sul", "5": "Centro-Oeste"}


# ==============================================================================
# PIPELINE DE DADOS (API SIDRA/IBGE + CACHE PARQUET)
# ==============================================================================
def escolher_variavel_contagem(meta: dict) -> str:
    for v in meta.get("variaveis", []):
        unid = v.get("unidade", "").lower()
        nome = v.get("nome", "").lower()
        if "mil" in unid and not any(x in nome for x in ("médio", "mediano", "massa")):
            return str(v["id"])
    return str(meta["variaveis"][0]["id"])


def consultar_sidra_aa(
    tabela_id: str,
    meta: dict,
    termo_alvo: str,
    var_preferida: str | None = None,
) -> pl.DataFrame:
    partes_class = []
    nome_class_alvo = None

    for c in meta.get("classificacoes", []):
        cid = c["id"]
        cnome = c["nome"].strip()
        cnome_low = cnome.lower()
        cats = c.get("categorias", [])
        cats_low = [cat["nome"].lower() for cat in cats]

        eh_alvo = nome_class_alvo is None and (
            termo_alvo.lower() in cnome_low
            or any(termo_alvo.lower() in x for x in cats_low)
        )

        if eh_alvo:
            nome_class_alvo = cnome
            partes_class.append(f"c{cid}/all")
        else:
            cat_total = next(
                (cat["id"] for cat in cats if cat["nome"].strip().lower() == "total"),
                None,
            )
            if cat_total is not None:
                partes_class.append(f"c{cid}/{cat_total}")

    var_id = var_preferida if var_preferida else escolher_variavel_contagem(meta)
    class_path = "/" + "/".join(partes_class) if partes_class else ""

    url = f"https://apisidra.ibge.gov.br/values/t/{tabela_id}/n1/all/n2/all/n3/all/v/{var_id}/p/all{class_path}"
    raw = httpx.get(url, timeout=60.0).raise_for_status().json()

    headers = raw[0]
    records = raw[1:]

    col_cat = next(
        (
            k
            for k, v in headers.items()
            if k.startswith("D")
            and k.endswith("N")
            and nome_class_alvo
            and nome_class_alvo.lower() == v.strip().lower()
        ),
        next(
            (
                k
                for k, v in headers.items()
                if k.startswith("D")
                and k.endswith("N")
                and nome_class_alvo
                and nome_class_alvo.lower() in v.lower()
            ),
            "D4N",
        ),
    )

    return (
        pl.DataFrame(records)
        .select(
            pl.col("NC").alias("nivel"),
            pl.col("D1C").alias("cod_territorio"),
            pl.col("D1N").alias("territorio"),
            pl.col("D3C").alias("periodo_cod"),
            pl.col(col_cat).alias("categoria"),
            pl.col("V").alias("valor_bruto"),
        )
        .filter(~pl.col("valor_bruto").is_in(["...", "-", "X", ".."]))
        .with_columns(pl.col("valor_bruto").cast(pl.Float64).alias("valor"))
        .drop("valor_bruto")
    )


def carregar_bases(forcar_atualizacao: bool = False) -> dict[str, pl.DataFrame]:
    p_7531 = DATA_DIR / "tabela_7531_completa.parquet"
    p_fontes = DATA_DIR / "fontes_pessoas_v2.parquet"
    p_ocup = DATA_DIR / "ocupacao_v2.parquet"

    if forcar_atualizacao:
        for p in (p_7531, p_fontes, p_ocup):
            if p.exists():
                p.unlink()

    # 1. Tabela 7531 (13 estratos percentuais da PNAD Contínua Anual)
    if not p_7531.exists() or pl.read_parquet(p_7531).height == 0:
        meta_7531 = httpx.get(
            "https://servicodados.ibge.gov.br/api/v3/agregados/7531/metadados", timeout=30.0
        ).json()
        cid = meta_7531["classificacoes"][0]["id"]
        vid = meta_7531["variaveis"][0]["id"]
        raw = (
            httpx.get(
                f"https://apisidra.ibge.gov.br/values/t/7531/n1/all/n2/all/n3/all/v/{vid}/p/all/c{cid}/all",
                timeout=60.0,
            )
            .raise_for_status()
            .json()[1:]
        )

        chaves_alvo = set(PONTOS_MEDIOS_7531.keys())
        col_cat = next(
            k
            for k in raw[0].keys()
            if k.startswith("D")
            and k.endswith("N")
            and any(r.get(k) in chaves_alvo for r in raw[:40])
        )

        df_7531 = (
            pl.DataFrame(raw)
            .select(
                pl.col("NC").alias("nivel"),
                pl.col("D1C").alias("cod_territorio"),
                pl.col("D1N").alias("territorio"),
                pl.col("D3C").cast(pl.Int32).alias("ano"),
                pl.col(col_cat).alias("estrato"),
                pl.col("V").alias("valor_bruto"),
            )
            .filter(
                (~pl.col("valor_bruto").is_in(["...", "-", "X", ".."]))
                & (pl.col("estrato").is_in(list(PONTOS_MEDIOS_7531.keys())))
            )
            .with_columns(
                pl.col("valor_bruto").cast(pl.Float64).alias("renda_media"),
                pl.col("estrato").replace(PONTOS_MEDIOS_7531).cast(pl.Float64).alias("percentil_acum"),
            )
            .drop("valor_bruto")
        )
        df_7531.write_parquet(p_7531)
    else:
        df_7531 = pl.read_parquet(p_7531)

    # Interpola continuamente as 8 faixas de Salário Mínimo
    cortes_sm = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]) * SALARIO_MINIMO_BASE
    reg_sm = []
    for (nivel, cod_terr, terr, ano), sub in df_7531.group_by(
        ["nivel", "cod_territorio", "territorio", "ano"]
    ):
        sub_ord = sub.sort("percentil_acum")
        rendas, percs = sub_ord["renda_media"].to_list(), sub_ord["percentil_acum"].to_list()
        if len(rendas) < 10:
            continue
        xp = np.array([0.0] + rendas + [max(rendas[-1] * 2.5, cortes_sm[-1] * 1.2)])
        fp = np.array([0.0] + percs + [100.0])
        c = np.interp(cortes_sm, xp, fp)
        limites = [0.0, c[0], c[1], c[2], c[3], c[4], c[5], c[6], 100.0]
        for i, (nome_f, _) in enumerate(FAIXAS_8):
            reg_sm.append(
                {
                    "nivel": nivel,
                    "cod_territorio": cod_terr,
                    "territorio": terr,
                    "ano": ano,
                    "categoria": nome_f,
                    "percentual": round(float(limites[i + 1] - limites[i]), 1),
                }
            )
    df_sm = pl.DataFrame(reg_sm)

    # 2. Indicadores de Desigualdade e Renda Real por Estrato (Tabela 7531)
    estratos_base10 = ["Até o P5", "Maior que o P5 até o P10"]
    estratos_top10 = ["Maior que o P90 até o P95", "Maior que o P95 até o P99", "Maior que o P99"]

    df_desig = (
        df_7531.join(MAPA_ESTRATOS_BOLO, on="estrato", how="inner")
        .group_by(["nivel", "cod_territorio", "territorio", "ano"])
        .agg(
            (
                (pl.col("renda_media") * pl.col("peso_pop"))
                .filter(pl.col("estrato").is_in(estratos_base10))
                .sum()
                / 10.0
            )
            .round(2)
            .alias("renda_media_base10"),
            (
                (pl.col("renda_media") * pl.col("peso_pop"))
                .filter(pl.col("grupo_bolo") == "50% mais pobres")
                .sum()
                / 50.0
            )
            .round(2)
            .alias("renda_media_base50"),
            (
                (pl.col("renda_media") * pl.col("peso_pop"))
                .filter(pl.col("estrato").is_in(estratos_top10))
                .sum()
                / 10.0
            )
            .round(2)
            .alias("renda_media_top10"),
        )
        .with_columns(
            (pl.col("renda_media_top10") / pl.col("renda_media_base10"))
            .round(1)
            .alias("razao_topo10_base10"),
            (pl.col("renda_media_top10") / pl.col("renda_media_base50"))
            .round(1)
            .alias("razao_topo10_base50"),
        )
        .sort(["nivel", "territorio", "ano"])
    )

    # 3. Tabela 7426 (Pessoas por Fonte de Rendimento)
    if not p_fontes.exists() or pl.read_parquet(p_fontes).height == 0:
        meta_7426 = httpx.get(
            "https://servicodados.ibge.gov.br/api/v3/agregados/7426/metadados", timeout=30.0
        ).json()
        df_fontes = consultar_sidra_aa("7426", meta_7426, termo_alvo="trabalho").with_columns(
            pl.col("periodo_cod").cast(pl.Int32).alias("ano"),
            (pl.col("valor") / 1000.0).alias("milhoes_pessoas"),
        )
        df_fontes.write_parquet(p_fontes)
    else:
        df_fontes = pl.read_parquet(p_fontes)

    # 4. Tabela 4092 (Condição em relação à força de trabalho - 4º trimestre)
    if not p_ocup.exists() or pl.read_parquet(p_ocup).height == 0:
        meta_4092 = httpx.get(
            "https://servicodados.ibge.gov.br/api/v3/agregados/4092/metadados", timeout=30.0
        ).json()
        df_ocup = (
            consultar_sidra_aa("4092", meta_4092, termo_alvo="condição", var_preferida="1641")
            .filter(pl.col("periodo_cod").str.ends_with("04"))
            .with_columns(
                pl.col("periodo_cod").str.slice(0, 4).cast(pl.Int32).alias("ano"),
                (pl.col("valor") / 1000.0).alias("milhoes_pessoas"),
            )
        )
        df_ocup.write_parquet(p_ocup)
    else:
        df_ocup = pl.read_parquet(p_ocup)

    # 5. Base consolidada de população 14+, taxa de ocupação e dependência assistencial
    df_ocup_low = df_ocup.with_columns(
        pl.col("categoria").str.strip_chars().str.to_lowercase().alias("c_low")
    )
    df_pop14 = (
        df_ocup_low.group_by(["nivel", "cod_territorio", "territorio", "ano"])
        .agg(
            pl.col("milhoes_pessoas")
            .filter(pl.col("c_low").str.contains("ocupada") & (~pl.col("c_low").str.contains("desocupada")))
            .sum()
            .alias("ocupados"),
            pl.col("milhoes_pessoas")
            .filter(pl.col("c_low").str.contains("desocupada"))
            .sum()
            .alias("desocupados"),
            pl.col("milhoes_pessoas")
            .filter(pl.col("c_low").str.contains("fora da força"))
            .sum()
            .alias("fora_forca"),
        )
        .with_columns(
            (pl.col("ocupados") + pl.col("desocupados") + pl.col("fora_forca")).alias("pop_14_mais")
        )
        .filter(pl.col("pop_14_mais") > 0)
        .with_columns(
            ((pl.col("ocupados") / pl.col("pop_14_mais")) * 100.0).round(1).alias("taxa_ocupacao")
        )
    )

    df_f_pivot = (
        df_fontes.with_columns(pl.col("categoria").str.to_lowercase().alias("c_low"))
        .with_columns(
            pl.when(pl.col("c_low").str.contains("efetivamente recebido"))
            .then(pl.lit("trab_milhoes"))
            .when(pl.col("c_low").str.contains("programas sociais"))
            .then(pl.lit("aux_milhoes"))
            .otherwise(None)
            .alias("tipo")
        )
        .filter(pl.col("tipo").is_not_null())
        .pivot(
            on="tipo",
            index=["nivel", "cod_territorio", "territorio", "ano"],
            values="milhoes_pessoas",
            aggregate_function="first",
        )
    )

    df_ate_1sm_all = (
        df_sm.filter(pl.col("categoria").is_in(FAIXAS_ATE_1SM))
        .group_by(["cod_territorio", "ano"])
        .agg(pl.col("percentual").sum().round(1).alias("pct_ate_1sm"))
    )

    df_consolidado = (
        df_pop14.join(df_f_pivot, on=["nivel", "cod_territorio", "territorio", "ano"], how="inner")
        .join(df_ate_1sm_all, on=["cod_territorio", "ano"], how="left")
        .join(
            df_desig.select(["cod_territorio", "ano", "razao_topo10_base10"]),
            on=["cod_territorio", "ano"],
            how="left",
        )
        .with_columns(
            ((pl.col("trab_milhoes") / pl.col("pop_14_mais")) * 100.0).round(1).alias("pct_trab"),
            ((pl.col("aux_milhoes") / pl.col("pop_14_mais")) * 100.0).round(1).alias("pct_aux"),
            ((pl.col("aux_milhoes") / pl.col("trab_milhoes")) * 100.0).round(1).alias("aux_por_100_trab"),
        )
        .sort(["nivel", "territorio", "ano"])
    )

    return {
        "df_7531": df_7531,
        "df_sm": df_sm,
        "df_desig": df_desig,
        "df_fontes": df_fontes,
        "df_ocup": df_ocup,
        "df_pop14": df_pop14,
        "df_consolidado": df_consolidado,
    }


BASES_INICIAIS = carregar_bases()
REGIOES_LIST = sorted(BASES_INICIAIS["df_sm"].filter(pl.col("nivel") == "2")["territorio"].unique().to_list())
ESTADOS_LIST = sorted(BASES_INICIAIS["df_sm"].filter(pl.col("nivel") == "3")["territorio"].unique().to_list())
TODOS_TERRITORIOS = ["Brasil"] + REGIOES_LIST + ESTADOS_LIST

TERRITORIOS_CHOICES = {
    "Nacional": {"Brasil": "Brasil"},
    "Grandes Regiões": {r: r for r in REGIOES_LIST},
    "Estados (UF)": {uf: uf for uf in ESTADOS_LIST},
}

ANOS_SM = sorted(BASES_INICIAIS["df_sm"]["ano"].unique().to_list())
ANOS_COMUNS = sorted(BASES_INICIAIS["df_consolidado"]["ano"].unique().to_list())
ULTIMO_ANO_SM = ANOS_SM[-1]
ULTIMO_ANO_COMUM = ANOS_COMUNS[-1]


# ==============================================================================
# HELPER PARA ÍCONES NO SUBHEADER
# ==============================================================================
def aba_titulo(svg_path: str, texto: str):
    return ui.HTML(
        f'<span class="subnav-item">'
        f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">{svg_path}</svg>'
        f"<span>{texto}</span></span>"
    )


ICON_BARRAS = '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>'
ICON_FONTES = '<rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/>'
ICON_COMP = '<line x1="18" y1="3" x2="18" y2="21"/><polyline points="14 7 18 3 22 7"/><line x1="6" y1="21" x2="6" y2="3"/><polyline points="2 17 6 21 10 17"/>'
ICON_PIRAMIDE = '<polygon points="12 2 2 19 22 19 12 2"/><line x1="6" y1="13" x2="18" y2="13"/>'
ICON_ESTADOS = '<polygon points="1 6 1 22 8 18 16 22 23 18 23 2 16 6 8 2 1 6"/><line x1="8" y1="2" x2="8" y2="18"/><line x1="16" y1="6" x2="16" y2="22"/>'
ICON_TEMPO = '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>'
ICON_DADOS = '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>'


# ==============================================================================
# ESTILO INSTITUCIONAL (3 TONS: #0F2C59, #2563EB, #E86F2C)
# ==============================================================================
CUSTOM_CSS = """
:root {
  --cor-base: #0F2C59;
  --cor-comp: #2563EB;
  --cor-destaque: #E86F2C;
  --fundo-pagina: #F4F7FB;
  --borda-suave: #DCE5F2;
}

body {
  background-color: var(--fundo-pagina);
  color: #1E293B;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

/* Cabeçalho Principal (HEAD) */
.obs-hero-head {
  background: linear-gradient(135deg, #0F2C59 0%, #173F7A 100%);
  color: #FFFFFF;
  padding: 20px 32px 18px 32px;
  border-bottom: 3px solid var(--cor-destaque);
}

.obs-hero-inner {
  max-width: 1520px;
  margin: 0 auto;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
}

.obs-title {
  font-size: 1.65rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  margin: 0;
  color: #FFFFFF;
}

.obs-subtitle {
  font-size: 0.92rem;
  color: #CBD5E1;
  margin: 4px 0 0 0;
}

.obs-badge {
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.24);
  color: #F8FAFC;
  padding: 6px 14px;
  border-radius: 999px;
  font-size: 0.82rem;
  font-weight: 500;
}

.obs-badge span {
  color: #FDBA74;
  font-weight: 600;
}

/* Subcabeçalho de Navegação (SUBHEAD com Ícones) */
.obs-subhead-wrapper > .nav-underline {
  background-color: #FFFFFF;
  padding: 0 32px;
  border-bottom: 1px solid var(--borda-suave);
  box-shadow: 0 2px 8px rgba(15, 44, 89, 0.05);
  gap: 6px;
}

.obs-subhead-wrapper > .nav-underline .nav-link {
  color: #475569;
  font-weight: 500;
  font-size: 0.92rem;
  padding: 13px 14px;
  border-bottom-width: 3px;
  transition: all 0.15s ease;
}

.obs-subhead-wrapper > .nav-underline .nav-link:hover {
  color: var(--cor-base);
  border-bottom-color: #93C5FD;
}

.obs-subhead-wrapper > .nav-underline .nav-link.active {
  color: var(--cor-base);
  font-weight: 700;
  border-bottom-color: var(--cor-destaque);
}

.subnav-item {
  display: inline-flex;
  align-items: center;
  gap: 7px;
}

.obs-subhead-wrapper > .tab-content {
  max-width: 1520px;
  margin: 22px auto 40px auto;
  padding: 0 28px;
}

/* Barra de Controles Horizontal Compacta */
.control-strip {
  background: #FFFFFF;
  border: 1px solid var(--borda-suave);
  border-radius: 10px;
  padding: 14px 20px;
  margin-bottom: 18px;
  box-shadow: 0 1px 4px rgba(15, 44, 89, 0.04);
  display: flex;
  flex-wrap: wrap;
  align-items: flex-end;
  gap: 20px;
}

.control-strip .form-group {
  margin-bottom: 0 !important;
  min-width: 220px;
}

/* Cartões KPI nos 3 tons */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 16px;
  margin-bottom: 18px;
}

@media (max-width: 900px) {
  .kpi-grid {
    grid-template-columns: 1fr;
  }
}

.kpi-box {
  background: #FFFFFF;
  border: 1px solid var(--borda-suave);
  border-radius: 10px;
  padding: 16px 20px;
  box-shadow: 0 1px 4px rgba(15, 44, 89, 0.04);
}

.kpi-box.tone-base { border-left: 5px solid var(--cor-base); }
.kpi-box.tone-comp { border-left: 5px solid var(--cor-comp); }
.kpi-box.tone-accent { border-left: 5px solid var(--cor-destaque); }

.kpi-label {
  font-size: 0.82rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  color: #64748B;
  margin-bottom: 4px;
}

.kpi-val {
  font-size: 1.75rem;
  font-weight: 700;
  color: var(--cor-base);
  line-height: 1.15;
}

.kpi-box.tone-accent .kpi-val {
  color: var(--cor-destaque);
}

.kpi-sub {
  font-size: 0.80rem;
  color: #64748B;
  margin-top: 4px;
}

/* Cartões dos Gráficos */
.card {
  border: 1px solid var(--borda-suave);
  border-radius: 10px;
  box-shadow: 0 2px 8px rgba(15, 44, 89, 0.04);
  background: #FFFFFF;
}

.card-header {
  background-color: #F8FAFC;
  border-bottom: 1px solid var(--borda-suave);
  font-weight: 600;
  color: var(--cor-base);
  padding: 12px 18px;
}

/* Sub-abas internas (Pills) */
.nav-pills {
  margin-bottom: 14px;
  gap: 8px;
}

.nav-pills .nav-link {
  color: var(--cor-base);
  background: #FFFFFF;
  border: 1px solid var(--borda-suave);
  border-radius: 8px;
  font-weight: 500;
  font-size: 0.88rem;
  padding: 8px 16px;
}

.nav-pills .nav-link.active {
  background-color: var(--cor-base) !important;
  border-color: var(--cor-base) !important;
  color: #FFFFFF !important;
}

.btn-obs-primary {
  background-color: var(--cor-base);
  border-color: var(--cor-base);
  color: #FFFFFF;
}

.btn-obs-primary:hover {
  background-color: #173F7A;
  border-color: #173F7A;
  color: #FFFFFF;
}

.btn-obs-accent {
  background-color: var(--cor-destaque);
  border-color: var(--cor-destaque);
  color: #FFFFFF;
}

.btn-obs-accent:hover {
  background-color: #C95B1E;
  border-color: #C95B1E;
  color: #FFFFFF;
}
"""


# ==============================================================================
# INTERFACE DO USUÁRIO (HEAD + SUBHEAD COM ÍCONES + ABAS EM LARGURA TOTAL)
# ==============================================================================
app_ui = ui.page_fluid(
    ui.tags.head(ui.tags.style(CUSTOM_CSS)),
    # --------------------------------------------------------------------------
    # HEAD: TÍTULO EM DESTAQUE
    # --------------------------------------------------------------------------
    ui.div(
        ui.div(
            ui.div(
                ui.h1("Observatório Socioeconômico Brasil", class_="obs-title"),
                ui.p(
                    "Indicadores de Distribuição de Renda, Mercado de Trabalho e Programas Sociais — PNAD Contínua (IBGE)",
                    class_="obs-subtitle",
                ),
            ),
            ui.div(
                ui.HTML(f"Fonte: <span>SIDRA / IBGE</span> &nbsp;|&nbsp; SM Ref.: <span>R$ {SALARIO_MINIMO_BASE:,.0f}</span>".replace(",", ".")),
                class_="obs-badge",
            ),
            class_="obs-hero-inner",
        ),
        class_="obs-hero-head",
    ),
    # --------------------------------------------------------------------------
    # SUBHEAD: ABAS COM ÍCONES LOGO ABAIXO DO TÍTULO
    # --------------------------------------------------------------------------
    ui.div(
        ui.navset_underline(
            # ==================================================================
            # ABA 1: DISTRIBUIÇÃO DE RENDA (LARGURA TOTAL)
            # ==================================================================
            ui.nav_panel(
                aba_titulo(ICON_BARRAS, "Distribuição de Renda"),
                ui.div(
                    ui.input_select(
                        "territorio_sel",
                        "Território de Análise:",
                        choices=TERRITORIOS_CHOICES,
                        selected="Brasil",
                    ),
                    ui.input_radio_buttons(
                        "tipo_grafico_sm",
                        "Visualização:",
                        choices={"bar": "Barras Empilhadas (100%)", "area": "Área Contínua (100%)"},
                        selected="bar",
                        inline=True,
                    ),
                    ui.div(
                        ui.input_action_button(
                            "btn_atualizar_cache",
                            "Atualizar Dados IBGE",
                            class_="btn btn-obs-primary",
                        ),
                        style="margin-left: auto;",
                    ),
                    class_="control-strip",
                ),
                ui.div(
                    ui.div(
                        ui.div("População com até 1 SM", class_="kpi-label"),
                        ui.div(ui.output_text("kpi_ate_1sm"), class_="kpi-val"),
                        ui.div(f"Referência: {ULTIMO_ANO_SM} (até R$ 1.518)", class_="kpi-sub"),
                        class_="kpi-box tone-accent",
                    ),
                    ui.div(
                        ui.div("Taxa de Ocupação (14+ anos)", class_="kpi-label"),
                        ui.div(ui.output_text("kpi_ocupacao"), class_="kpi-val"),
                        ui.div(f"Efetivamente trabalhando ({ULTIMO_ANO_COMUM})", class_="kpi-sub"),
                        class_="kpi-box tone-comp",
                    ),
                    ui.div(
                        ui.div("Desigualdade (Topo 10% / Base 10%)", class_="kpi-label"),
                        ui.div(ui.output_text("kpi_desigualdade"), class_="kpi-val"),
                        ui.div(f"Razão de renda média ({ULTIMO_ANO_SM})", class_="kpi-sub"),
                        class_="kpi-box tone-base",
                    ),
                    class_="kpi-grid",
                ),
                ui.card(
                    ui.card_header("Distribuição da População por Faixas de Salário Mínimo (%) — Série Completa"),
                    output_widget("plot_dist_sm"),
                    full_screen=True,
                ),
            ),
            # ==================================================================
            # ABA 2: FONTES DE RENDA & OCUPAÇÃO (SUB-ABAS EM LARGURA TOTAL)
            # ==================================================================
            ui.nav_panel(
                aba_titulo(ICON_FONTES, "Fontes & Ocupação"),
                ui.div(
                    ui.input_select(
                        "territorio_fontes_sel",
                        "Território de Análise:",
                        choices=TERRITORIOS_CHOICES,
                        selected="Brasil",
                    ),
                    ui.div(
                        ui.HTML(
                            "<small style='color:#64748B;'>Alterne entre as abas abaixo para visualizar cada série em tela cheia.</small>"
                        ),
                        style="align-self: center;",
                    ),
                    class_="control-strip",
                ),
                ui.navset_pill(
                    ui.nav_panel(
                        "Evolução por Fonte (Linhas)",
                        ui.card(
                            ui.card_header("Pessoas por Fonte de Rendimento — Trajetória Anual (Milhões)"),
                            output_widget("plot_fontes_linha"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Comparação por Fonte (Barras)",
                        ui.card(
                            ui.card_header("Comparação Direta entre Fontes de Rendimento por Ano (Milhões)"),
                            output_widget("plot_fontes_barra"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Situação de Ocupação (14+ anos)",
                        ui.card(
                            ui.card_header("Condição em Relação à Força de Trabalho (4º Trimestre — Milhões)"),
                            output_widget("plot_ocupacao"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Dependência Assistencial",
                        ui.card(
                            ui.card_header("Índice de Dependência Assistencial (Beneficiários de Auxílios por 100 Trabalhadores)"),
                            output_widget("plot_dependencia"),
                            full_screen=True,
                        ),
                    ),
                ),
            ),
            # ==================================================================
            # ABA 3: COMPARAÇÃO DIRETA (TERRITÓRIO A vs. B)
            # ==================================================================
            ui.nav_panel(
                aba_titulo(ICON_COMP, "Comparação A vs. B"),
                ui.div(
                    ui.input_select(
                        "comp_terr_a",
                        "Território A (Base Azul):",
                        choices=TERRITORIOS_CHOICES,
                        selected="Paraíba",
                    ),
                    ui.input_select(
                        "comp_terr_b",
                        "Território B (Destaque Âmbar):",
                        choices=TERRITORIOS_CHOICES,
                        selected="Brasil",
                    ),
                    ui.input_select(
                        "comp_ano",
                        "Ano da Pirâmide:",
                        choices=[str(a) for a in reversed(ANOS_SM)],
                        selected=str(ULTIMO_ANO_SM),
                    ),
                    class_="control-strip",
                ),
                ui.div(
                    ui.div(
                        ui.div("População com até 1 SM (A vs. B)", class_="kpi-label"),
                        ui.div(ui.output_text("kpi_comp_1sm"), class_="kpi-val"),
                        ui.div(ui.output_text("kpi_comp_1sm_sub"), class_="kpi-sub"),
                        class_="kpi-box tone-accent",
                    ),
                    ui.div(
                        ui.div("Taxa de Ocupação (A vs. B)", class_="kpi-label"),
                        ui.div(ui.output_text("kpi_comp_ocup"), class_="kpi-val"),
                        ui.div(ui.output_text("kpi_comp_ocup_sub"), class_="kpi-sub"),
                        class_="kpi-box tone-comp",
                    ),
                    ui.div(
                        ui.div("Desigualdade Topo 10% / Base 10%", class_="kpi-label"),
                        ui.div(ui.output_text("kpi_comp_desig"), class_="kpi-val"),
                        ui.div(ui.output_text("kpi_comp_desig_sub"), class_="kpi-sub"),
                        class_="kpi-box tone-base",
                    ),
                    class_="kpi-grid",
                ),
                ui.navset_pill(
                    ui.nav_panel(
                        "Pirâmide Espelhada (8 Faixas)",
                        ui.card(
                            ui.card_header("Estrutura Salarial Comparada Lado a Lado (%)"),
                            output_widget("plot_comp_piramide"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Trajetória: População até 1 SM",
                        ui.card(
                            ui.card_header("Evolução Histórica do Percentual Vivendo com até 1 Salário Mínimo"),
                            output_widget("plot_comp_traj_1sm"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Trajetória: Taxa de Ocupação",
                        ui.card(
                            ui.card_header("Evolução Histórica da Taxa de Ocupação (14+ anos)"),
                            output_widget("plot_comp_traj_ocup"),
                            full_screen=True,
                        ),
                    ),
                ),
            ),
            # ==================================================================
            # ABA 4: PIRÂMIDE & DESIGUALDADE REGIONAL
            # ==================================================================
            ui.nav_panel(
                aba_titulo(ICON_PIRAMIDE, "Pirâmide & Desigualdade"),
                ui.div(
                    ui.input_select(
                        "ano_regional",
                        "Ano de Referência:",
                        choices=[str(a) for a in reversed(ANOS_SM)],
                        selected=str(ULTIMO_ANO_SM),
                    ),
                    ui.div(
                        ui.HTML(
                            "<small style='color:#64748B;'>Visualização das 5 Grandes Regiões e repartição da massa salarial por estrato.</small>"
                        ),
                        style="align-self: center;",
                    ),
                    class_="control-strip",
                ),
                ui.navset_pill(
                    ui.nav_panel(
                        "Pirâmide Regional (8 Faixas)",
                        ui.card(
                            ui.card_header("Pirâmide Simétrica de Distribuição da Renda por Região"),
                            output_widget("plot_piramide"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Fatia do Bolo (R$ por R$ 100)",
                        ui.card(
                            ui.card_header("Apropriação da Renda: De cada R$ 100 gerados, quanto fica com cada grupo"),
                            output_widget("plot_bolo"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Razão Topo 10% / Base 10%",
                        ui.card(
                            ui.card_header("Evolução da Desigualdade Regional (Renda Média dos 10% Mais Ricos / 10% Mais Pobres)"),
                            output_widget("plot_desig_regional"),
                            full_screen=True,
                        ),
                    ),
                ),
            ),
            # ==================================================================
            # ABA 5: PANORAMA DOS 27 ESTADOS
            # ==================================================================
            ui.nav_panel(
                aba_titulo(ICON_ESTADOS, "Panorama dos Estados"),
                ui.div(
                    ui.input_select(
                        "ano_estados",
                        "Ano de Referência:",
                        choices=[str(a) for a in reversed(ANOS_COMUNS)],
                        selected=str(ULTIMO_ANO_COMUM),
                    ),
                    ui.input_checkbox_group(
                        "regioes_filtro_uf",
                        "Filtrar Regiões:",
                        choices=["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"],
                        selected=["Norte", "Nordeste", "Sudeste", "Sul", "Centro-Oeste"],
                        inline=True,
                    ),
                    class_="control-strip",
                ),
                ui.navset_pill(
                    ui.nav_panel(
                        "Ranking: % com até 1 SM",
                        ui.card(
                            ui.card_header("Ranking Estadual — Percentual da População Vivendo com até 1 Salário Mínimo"),
                            output_widget("plot_ranking_uf"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Barras Divergentes: Trabalho vs. Auxílios",
                        ui.card(
                            ui.card_header("Comparação Estadual — % da População (14+) com Auxílios vs. Renda do Trabalho"),
                            output_widget("plot_butterfly"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Quadrantes Socioeconômicos",
                        ui.card(
                            ui.card_header("Dispersão Estadual — Taxa de Ocupação vs. População com até 1 Salário Mínimo"),
                            output_widget("plot_quadrantes"),
                            full_screen=True,
                        ),
                    ),
                ),
            ),
            # ==================================================================
            # ABA 6: DINÂMICA TEMPORAL (2012 – 2025)
            # ==================================================================
            ui.nav_panel(
                aba_titulo(ICON_TEMPO, "Dinâmica Temporal"),
                ui.navset_pill(
                    ui.nav_panel(
                        "Slopegraph: Taxa de Ocupação (2012–2025)",
                        ui.div(
                            ui.input_radio_buttons(
                                "modo_slope",
                                "Modo de Destaque:",
                                choices={
                                    "destaques": "Destaques Automáticos",
                                    "todos": "Todos os 27 Estados",
                                    "regiao": "Por Região",
                                    "custom": "Seleção Manual",
                                },
                                selected="destaques",
                                inline=True,
                            ),
                            ui.panel_conditional(
                                "input.modo_slope === 'regiao'",
                                ui.input_select(
                                    "regiao_slope",
                                    "Região:",
                                    choices=["Nordeste", "Norte", "Sudeste", "Sul", "Centro-Oeste"],
                                    selected="Nordeste",
                                ),
                            ),
                            ui.panel_conditional(
                                "input.modo_slope === 'custom'",
                                ui.input_selectize(
                                    "ufs_slope_custom",
                                    "Estados:",
                                    choices=ESTADOS_LIST,
                                    selected=["Paraíba", "São Paulo", "Mato Grosso", "Santa Catarina"],
                                    multiple=True,
                                ),
                            ),
                            class_="control-strip",
                        ),
                        ui.card(
                            ui.card_header("Variação da Taxa de Ocupação entre o Início e o Fim da Série"),
                            output_widget("plot_slopegraph"),
                            full_screen=True,
                        ),
                    ),
                    ui.nav_panel(
                        "Mapa de Calor Temporal (% até 1 SM)",
                        ui.card(
                            ui.card_header("Evolução Cronológica por Estado — % da População com até 1 Salário Mínimo"),
                            output_widget("plot_heatmap"),
                            full_screen=True,
                        ),
                    ),
                ),
            ),
            # ==================================================================
            # ABA 7: DADOS & EXPORTAÇÃO
            # ==================================================================
            ui.nav_panel(
                aba_titulo(ICON_DADOS, "Dados & Exportação"),
                ui.div(
                    ui.input_select(
                        "dataset_export",
                        "Tabela:",
                        choices={
                            "consolidado": "Indicadores Consolidados (Painel Unificado)",
                            "sm": "Distribuição em 8 Faixas de Salário Mínimo (%)",
                            "desigualdade": "Renda Média por Estrato e Razões de Desigualdade",
                            "fontes": "Pessoas por Fonte de Rendimento (Milhões)",
                            "ocupacao": "Situação de Ocupação (Milhões, 14+ anos)",
                        },
                        selected="consolidado",
                    ),
                    ui.input_selectize(
                        "export_territorios",
                        "Territórios (vazio = todos):",
                        choices=TODOS_TERRITORIOS,
                        selected=[],
                        multiple=True,
                    ),
                    ui.input_slider(
                        "export_anos",
                        "Período:",
                        min=min(ANOS_SM),
                        max=max(ANOS_SM),
                        value=[min(ANOS_SM), max(ANOS_SM)],
                        step=1,
                        sep="",
                    ),
                    ui.div(
                        ui.download_button(
                            "download_csv",
                            "Baixar CSV",
                            class_="btn btn-obs-primary me-2",
                        ),
                        ui.download_button(
                            "download_parquet",
                            "Baixar Parquet",
                            class_="btn btn-obs-accent",
                        ),
                        style="margin-left: auto;",
                    ),
                    class_="control-strip",
                ),
                ui.card(
                    ui.card_header(ui.output_text("titulo_tabela_export")),
                    ui.output_data_frame("tabela_preview"),
                    full_screen=True,
                ),
            ),
            id="main_nav",
        ),
        class_="obs-subhead-wrapper",
    ),
    title="Observatório Socioeconômico Brasil — IBGE / PNAD",
)


# ==============================================================================
# LÓGICA REATIVA (SHINY SERVER)
# ==============================================================================
def server(input, output, session):
    bases_rv = reactive.Value(BASES_INICIAIS)

    # Sincroniza o seletor de território entre as abas 1 e 2
    @reactive.effect
    @reactive.event(input.territorio_sel)
    def _sync_terr_1_to_2():
        if input.territorio_fontes_sel() != input.territorio_sel():
            ui.update_select("territorio_fontes_sel", selected=input.territorio_sel())

    @reactive.effect
    @reactive.event(input.territorio_fontes_sel)
    def _sync_terr_2_to_1():
        if input.territorio_sel() != input.territorio_fontes_sel():
            ui.update_select("territorio_sel", selected=input.territorio_fontes_sel())

    @reactive.effect
    @reactive.event(input.btn_atualizar_cache)
    def _recarregar_ibge():
        ui.notification_show(
            "Consultando API SIDRA/IBGE e atualizando arquivos Parquet...",
            type="message",
            duration=4,
        )
        novas = carregar_bases(forcar_atualizacao=True)
        bases_rv.set(novas)
        ui.notification_show("Bases atualizadas com sucesso!", type="default", duration=3)

    # --------------------------------------------------------------------------
    # KPIs DA ABA 1
    # --------------------------------------------------------------------------
    @render.text
    def kpi_ate_1sm():
        df_sm = bases_rv()["df_sm"]
        terr = input.territorio_sel()
        val = df_sm.filter(
            (pl.col("territorio") == terr)
            & (pl.col("ano") == ULTIMO_ANO_SM)
            & (pl.col("categoria").is_in(FAIXAS_ATE_1SM))
        )["percentual"].sum()
        return f"{val:.1f}%"

    @render.text
    def kpi_ocupacao():
        df_pop14 = bases_rv()["df_pop14"]
        terr = input.territorio_sel()
        sub = df_pop14.filter((pl.col("territorio") == terr) & (pl.col("ano") == ULTIMO_ANO_COMUM))
        return "—" if sub.height == 0 else f"{sub['taxa_ocupacao'][0]:.1f}%"

    @render.text
    def kpi_desigualdade():
        df_desig = bases_rv()["df_desig"]
        terr = input.territorio_sel()
        sub = df_desig.filter((pl.col("territorio") == terr) & (pl.col("ano") == ULTIMO_ANO_SM))
        return "—" if sub.height == 0 else f"{sub['razao_topo10_base10'][0]:.1f}x"

    # --------------------------------------------------------------------------
    # ABA 1: DISTRIBUIÇÃO DE RENDA (TELA CHEIA)
    # --------------------------------------------------------------------------
    @render_widget
    def plot_dist_sm():
        df_sm = bases_rv()["df_sm"]
        terr = input.territorio_sel()
        mapa_cores = dict(FAIXAS_8)
        ordem_8 = [f[0] for f in FAIXAS_8]

        df_plot = df_sm.filter(pl.col("territorio") == terr).sort(["ano", "categoria"]).to_pandas()

        if input.tipo_grafico_sm() == "area":
            fig = px.area(
                df_plot,
                x="ano",
                y="percentual",
                color="categoria",
                category_orders={"categoria": ordem_8},
                color_discrete_map=mapa_cores,
                labels={"ano": "Ano", "percentual": "% da População", "categoria": "Faixa de Salário Mínimo"},
                title=f"Evolução Contínua da Distribuição de Renda (Área 100%) — {terr}",
            )
        else:
            fig = px.bar(
                df_plot,
                x="ano",
                y="percentual",
                color="categoria",
                barmode="stack",
                text="percentual",
                category_orders={"categoria": ordem_8},
                color_discrete_map=mapa_cores,
                labels={"ano": "Ano", "percentual": "% da População", "categoria": "Faixa de Salário Mínimo"},
                title=f"Distribuição da Renda em Salários Mínimos (%) — {terr}",
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="inside")

        fig.update_xaxes(dtick=1, title=dict(text="Ano", standoff=12))
        fig.update_layout(
            height=580,
            yaxis_range=[0, 100],
            plot_bgcolor="white",
            margin=dict(t=65, b=60, l=65, r=30),
        )
        return fig

    # --------------------------------------------------------------------------
    # ABA 2: FONTES & OCUPAÇÃO (CADA GRÁFICO EM LARGURA TOTAL)
    # --------------------------------------------------------------------------
    @reactive.calc
    def dados_fontes_terr():
        df_fontes = bases_rv()["df_fontes"]
        terr = input.territorio_fontes_sel()
        excluir = {
            "total",
            "todas as fontes",
            "com rendimento",
            "sem rendimento",
            "habitualmente recebido em todos os trabalhos",
        }
        return (
            df_fontes.filter(
                (pl.col("territorio") == terr)
                & (~pl.col("categoria").str.strip_chars().str.to_lowercase().is_in(excluir))
            )
            .with_columns(
                pl.when(pl.col("categoria").str.to_lowercase().str.contains("efetivamente recebido"))
                .then(pl.lit("Trabalho (rendimento efetivo)"))
                .otherwise(pl.col("categoria"))
                .alias("fonte")
            )
            .sort("ano")
            .to_pandas()
        )

    def _mapa_cores_fontes() -> dict[str, str]:
        return {
            "Trabalho (rendimento efetivo)": COR_BASE,
            "Programas sociais e outros auxílios (Bolsa Família, BPC, etc.)": COR_DESTAQUE,
            "Programas sociais do governo": COR_DESTAQUE,
            "Aposentadoria e pensão": COR_COMPLEMENTAR,
            "Outras fontes": "#64748B",
            "Aluguel e arrendamento": "#60A5FA",
            "Pensão alimentícia, doação e mesada de não morador": "#94A3B8",
            "Outros rendimentos": "#CBD5E1",
        }

    @render_widget
    def plot_fontes_linha():
        terr = input.territorio_fontes_sel()
        fig = px.line(
            dados_fontes_terr(),
            x="ano",
            y="milhoes_pessoas",
            color="fonte",
            markers=True,
            color_discrete_map=_mapa_cores_fontes(),
            labels={"ano": "Ano", "milhoes_pessoas": "Milhões de Pessoas", "fonte": "Fonte de Rendimento"},
            title=f"Evolução de Pessoas por Fonte de Rendimento — {terr}",
        )
        fig.update_traces(line=dict(width=2.6), marker=dict(size=7))
        fig.update_xaxes(dtick=1, title=dict(text="Ano", standoff=14))
        fig.update_layout(
            height=560,
            plot_bgcolor="white",
            margin=dict(t=65, b=115, l=65, r=30),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        )
        return fig

    @render_widget
    def plot_fontes_barra():
        terr = input.territorio_fontes_sel()
        fig = px.bar(
            dados_fontes_terr(),
            x="ano",
            y="milhoes_pessoas",
            color="fonte",
            barmode="group",
            color_discrete_map=_mapa_cores_fontes(),
            labels={"ano": "Ano", "milhoes_pessoas": "Milhões de Pessoas", "fonte": "Fonte de Rendimento"},
            title=f"Comparação Direta por Fonte de Rendimento — {terr}",
        )
        fig.update_xaxes(dtick=1, title=dict(text="Ano", standoff=14))
        fig.update_layout(
            height=560,
            plot_bgcolor="white",
            margin=dict(t=65, b=115, l=65, r=30),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        )
        return fig

    @render_widget
    def plot_ocupacao():
        df_ocup = bases_rv()["df_ocup"]
        terr = input.territorio_fontes_sel()
        mapa_ocup = {
            "na força de trabalho - ocupada": "Efetivamente trabalhando (Ocupados)",
            "na força de trabalho - desocupada": "Sem emprego e procurando (Desocupados)",
            "fora da força de trabalho": "Fora da força de trabalho (Não trabalha nem procura / Auxílios / Aposentados)",
        }

        df_g3 = (
            df_ocup.with_columns(pl.col("categoria").str.strip_chars().str.to_lowercase().alias("cat_lower"))
            .filter((pl.col("territorio") == terr) & (pl.col("cat_lower").is_in(list(mapa_ocup.keys()))))
            .with_columns(pl.col("cat_lower").replace(mapa_ocup).alias("situacao"))
            .sort("ano")
            .to_pandas()
        )

        fig = px.bar(
            df_g3,
            x="ano",
            y="milhoes_pessoas",
            color="situacao",
            barmode="stack",
            text="milhoes_pessoas",
            color_discrete_map={
                "Efetivamente trabalhando (Ocupados)": COR_BASE,
                "Sem emprego e procurando (Desocupados)": COR_DESTAQUE,
                "Fora da força de trabalho (Não trabalha nem procura / Auxílios / Aposentados)": "#93C5FD",
            },
            labels={
                "ano": "Ano",
                "milhoes_pessoas": "Milhões de Pessoas (14+ anos)",
                "situacao": "Condição de Trabalho",
            },
            title=f"População (14+ anos) por Situação de Trabalho — {terr}",
        )
        fig.update_traces(texttemplate="%{text:.1f}M", textposition="inside")
        fig.update_xaxes(dtick=1, title=dict(text="Ano", standoff=14))
        fig.update_layout(
            height=560,
            plot_bgcolor="white",
            margin=dict(t=65, b=110, l=65, r=30),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        )
        return fig

    @render_widget
    def plot_dependencia():
        df_cons = bases_rv()["df_consolidado"]
        terr = input.territorio_fontes_sel()
        df_dep = df_cons.filter(pl.col("territorio") == terr).sort("ano").to_pandas()

        fig = px.area(
            df_dep,
            x="ano",
            y="aux_por_100_trab",
            markers=True,
            text="aux_por_100_trab",
            labels={
                "ano": "Ano",
                "aux_por_100_trab": "Beneficiários por 100 Trabalhadores",
            },
            title=f"Índice de Dependência Assistencial (Auxílios por 100 Trabalhadores) — {terr}",
        )
        fig.update_traces(
            line=dict(color=COR_DESTAQUE, width=2.8),
            marker=dict(color=COR_DESTAQUE, size=8),
            fillcolor="rgba(232, 111, 44, 0.16)",
            texttemplate="%{text:.1f}",
            textposition="top center",
        )
        fig.update_xaxes(dtick=1, title=dict(text="Ano", standoff=12))
        fig.update_layout(height=560, plot_bgcolor="white", margin=dict(t=65, b=60, l=65, r=30))
        return fig

    # --------------------------------------------------------------------------
    # ABA 3: COMPARAÇÃO DIRETA LADO A LADO (A vs. B)
    # --------------------------------------------------------------------------
    @render.text
    def kpi_comp_1sm():
        df_sm = bases_rv()["df_sm"]
        ano = int(input.comp_ano())
        va = df_sm.filter(
            (pl.col("territorio") == input.comp_terr_a())
            & (pl.col("ano") == ano)
            & (pl.col("categoria").is_in(FAIXAS_ATE_1SM))
        )["percentual"].sum()
        vb = df_sm.filter(
            (pl.col("territorio") == input.comp_terr_b())
            & (pl.col("ano") == ano)
            & (pl.col("categoria").is_in(FAIXAS_ATE_1SM))
        )["percentual"].sum()
        return f"{va:.1f}% vs. {vb:.1f}%"

    @render.text
    def kpi_comp_1sm_sub():
        df_sm = bases_rv()["df_sm"]
        ano = int(input.comp_ano())
        va = df_sm.filter(
            (pl.col("territorio") == input.comp_terr_a())
            & (pl.col("ano") == ano)
            & (pl.col("categoria").is_in(FAIXAS_ATE_1SM))
        )["percentual"].sum()
        vb = df_sm.filter(
            (pl.col("territorio") == input.comp_terr_b())
            & (pl.col("ano") == ano)
            & (pl.col("categoria").is_in(FAIXAS_ATE_1SM))
        )["percentual"].sum()
        return f"Diferença (A − B): {va - vb:+.1f} p.p. em {ano}"

    @render.text
    def kpi_comp_ocup():
        df_pop14 = bases_rv()["df_pop14"]
        ano = min(int(input.comp_ano()), ULTIMO_ANO_COMUM)
        sa = df_pop14.filter((pl.col("territorio") == input.comp_terr_a()) & (pl.col("ano") == ano))
        sb = df_pop14.filter((pl.col("territorio") == input.comp_terr_b()) & (pl.col("ano") == ano))
        if sa.height == 0 or sb.height == 0:
            return "—"
        return f"{sa['taxa_ocupacao'][0]:.1f}% vs. {sb['taxa_ocupacao'][0]:.1f}%"

    @render.text
    def kpi_comp_ocup_sub():
        df_pop14 = bases_rv()["df_pop14"]
        ano = min(int(input.comp_ano()), ULTIMO_ANO_COMUM)
        sa = df_pop14.filter((pl.col("territorio") == input.comp_terr_a()) & (pl.col("ano") == ano))
        sb = df_pop14.filter((pl.col("territorio") == input.comp_terr_b()) & (pl.col("ano") == ano))
        if sa.height == 0 or sb.height == 0:
            return ""
        diff = sa["taxa_ocupacao"][0] - sb["taxa_ocupacao"][0]
        return f"Diferença (A − B): {diff:+.1f} p.p. em {ano}"

    @render.text
    def kpi_comp_desig():
        df_desig = bases_rv()["df_desig"]
        ano = int(input.comp_ano())
        sa = df_desig.filter((pl.col("territorio") == input.comp_terr_a()) & (pl.col("ano") == ano))
        sb = df_desig.filter((pl.col("territorio") == input.comp_terr_b()) & (pl.col("ano") == ano))
        if sa.height == 0 or sb.height == 0:
            return "—"
        return f"{sa['razao_topo10_base10'][0]:.1f}x vs. {sb['razao_topo10_base10'][0]:.1f}x"

    @render.text
    def kpi_comp_desig_sub():
        return f"{input.comp_terr_a()} vs. {input.comp_terr_b()} ({input.comp_ano()})"

    @render_widget
    def plot_comp_piramide():
        df_sm = bases_rv()["df_sm"]
        ta, tb = input.comp_terr_a(), input.comp_terr_b()
        ano = int(input.comp_ano())
        nomes_faixas = [f[0] for f in FAIXAS_8]

        df_ordem = pl.DataFrame({"categoria": nomes_faixas})
        sub_a = (
            df_ordem.join(
                df_sm.filter((pl.col("territorio") == ta) & (pl.col("ano") == ano)),
                on="categoria",
                how="left",
            )
            .with_columns(pl.col("percentual").fill_null(0.0))
        )
        sub_b = (
            df_ordem.join(
                df_sm.filter((pl.col("territorio") == tb) & (pl.col("ano") == ano)),
                on="categoria",
                how="left",
            )
            .with_columns(pl.col("percentual").fill_null(0.0))
        )

        vals_a = sub_a["percentual"].to_list()
        vals_b = sub_b["percentual"].to_list()

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=nomes_faixas,
                x=[-v for v in vals_a],
                name=ta,
                orientation="h",
                marker_color=COR_BASE,
                text=[f"{v:.1f}%" for v in vals_a],
                textposition="outside",
                hovertemplate=f"<b>{ta}</b><br>%{{y}}: %{{text}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                y=nomes_faixas,
                x=vals_b,
                name=tb,
                orientation="h",
                marker_color=COR_DESTAQUE,
                text=[f"{v:.1f}%" for v in vals_b],
                textposition="outside",
                hovertemplate=f"<b>{tb}</b><br>%{{y}}: %{{text}}<extra></extra>",
            )
        )

        lim = max(max(vals_a + vals_b) + 8.0, 42.0)
        fig.update_layout(
            title=f"Pirâmide Espelhada: {ta} vs. {tb} ({ano})",
            barmode="relative",
            height=580,
            xaxis=dict(
                range=[-lim, lim],
                tickvals=[-40, -30, -20, -10, 0, 10, 20, 30, 40],
                ticktext=["40%", "30%", "20%", "10%", "0%", "10%", "20%", "30%", "40%"],
                title="% da População em cada Faixa Salarial",
            ),
            yaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
            plot_bgcolor="white",
        )
        return fig

    @render_widget
    def plot_comp_traj_1sm():
        df_sm = bases_rv()["df_sm"]
        ta, tb = input.comp_terr_a(), input.comp_terr_b()
        df_traj = (
            df_sm.filter(
                (pl.col("territorio").is_in([ta, tb])) & (pl.col("categoria").is_in(FAIXAS_ATE_1SM))
            )
            .group_by(["territorio", "ano"])
            .agg(pl.col("percentual").sum().round(1).alias("pct_ate_1sm"))
            .sort("ano")
            .to_pandas()
        )
        fig = px.line(
            df_traj,
            x="ano",
            y="pct_ate_1sm",
            color="territorio",
            markers=True,
            color_discrete_map={ta: COR_BASE, tb: COR_DESTAQUE},
            labels={"ano": "Ano", "pct_ate_1sm": "% com até 1 SM", "territorio": "Território"},
            title=f"População com até 1 SM: {ta} vs. {tb}",
        )
        fig.update_traces(line=dict(width=2.8), marker=dict(size=8))
        fig.update_xaxes(dtick=1)
        fig.update_layout(height=540, plot_bgcolor="white")
        return fig

    @render_widget
    def plot_comp_traj_ocup():
        df_pop14 = bases_rv()["df_pop14"]
        ta, tb = input.comp_terr_a(), input.comp_terr_b()
        df_traj = df_pop14.filter(pl.col("territorio").is_in([ta, tb])).sort("ano").to_pandas()
        fig = px.line(
            df_traj,
            x="ano",
            y="taxa_ocupacao",
            color="territorio",
            markers=True,
            color_discrete_map={ta: COR_BASE, tb: COR_DESTAQUE},
            labels={"ano": "Ano", "taxa_ocupacao": "Taxa de Ocupação (%)", "territorio": "Território"},
            title=f"Taxa de Ocupação (14+): {ta} vs. {tb}",
        )
        fig.update_traces(line=dict(width=2.8), marker=dict(size=8))
        fig.update_xaxes(dtick=1)
        fig.update_layout(height=540, plot_bgcolor="white")
        return fig

    # --------------------------------------------------------------------------
    # ABA 4: PIRÂMIDE & DESIGUALDADE REGIONAL (LARGURA TOTAL)
    # --------------------------------------------------------------------------
    @render_widget
    def plot_piramide():
        df_sm = bases_rv()["df_sm"]
        ano_sel = int(input.ano_regional())
        df_reg = df_sm.filter((pl.col("nivel") == "2") & (pl.col("ano") == ano_sel))
        regioes = sorted(df_reg["territorio"].unique().to_list())

        nomes_faixas = [f[0] for f in FAIXAS_8]
        cores_faixas = [f[1] for f in FAIXAS_8]

        fig = make_subplots(
            rows=1,
            cols=len(regioes),
            subplot_titles=regioes,
            shared_yaxes=True,
            horizontal_spacing=0.04,
        )

        for idx, reg in enumerate(regioes, start=1):
            sub = (
                pl.DataFrame({"categoria": nomes_faixas})
                .join(df_reg.filter(pl.col("territorio") == reg), on="categoria", how="left")
                .with_columns(pl.col("percentual").fill_null(0.0))
            )
            vals = sub["percentual"].to_list()
            bases = [-v / 2.0 for v in vals]

            fig.add_trace(
                go.Bar(
                    name=reg,
                    y=nomes_faixas,
                    x=vals,
                    base=bases,
                    orientation="h",
                    marker=dict(color=cores_faixas, line=dict(color="white", width=1)),
                    text=[f"{v:.1f}%" for v in vals],
                    textposition="auto",
                    textangle=0,
                    insidetextanchor="middle",
                    hovertemplate="<b>%{y}</b><br>População: %{x:.1f}%<extra>" + reg + "</extra>",
                    showlegend=False,
                ),
                row=1,
                col=idx,
            )

        fig.update_xaxes(range=[-42, 42], showticklabels=False, showgrid=False, zeroline=False)
        fig.update_yaxes(showgrid=True, gridcolor="rgba(200, 200, 200, 0.25)", automargin=True)
        fig.update_layout(
            title=f"Pirâmide de Distribuição da Renda por Região — Todas as Faixas ({ano_sel})",
            height=600,
            bargap=0.08,
            margin=dict(t=70, b=30, l=240, r=20),
            plot_bgcolor="white",
        )
        return fig

    @render_widget
    def plot_bolo():
        df_7531 = bases_rv()["df_7531"]
        ano_sel = int(input.ano_regional())
        df_bolo = (
            df_7531.filter((pl.col("nivel").is_in(["1", "2"])) & (pl.col("ano") == ano_sel))
            .join(MAPA_ESTRATOS_BOLO, on="estrato", how="inner")
            .with_columns((pl.col("renda_media") * pl.col("peso_pop")).alias("massa_relativa"))
            .group_by(["territorio", "grupo_bolo"])
            .agg(pl.col("massa_relativa").sum().alias("massa_grupo"))
            .with_columns(
                ((pl.col("massa_grupo") / pl.col("massa_grupo").sum().over("territorio")) * 100.0)
                .round(1)
                .alias("reais_por_100")
            )
            .sort(["territorio", "grupo_bolo"])
            .to_pandas()
        )

        fig = px.bar(
            df_bolo,
            y="territorio",
            x="reais_por_100",
            color="grupo_bolo",
            orientation="h",
            barmode="stack",
            text="reais_por_100",
            category_orders={"grupo_bolo": ["50% mais pobres", "40% intermediários", "10% mais ricos"]},
            color_discrete_map={
                "50% mais pobres": COR_DESTAQUE,
                "40% intermediários": "#60A5FA",
                "10% mais ricos": COR_BASE,
            },
            labels={"territorio": "", "reais_por_100": "R$ a cada R$ 100 gerados", "grupo_bolo": "Grupo"},
            title=f"Fatia do Bolo: De cada R$ 100 gerados, quanto fica com cada grupo ({ano_sel})",
        )
        fig.update_traces(texttemplate="R$ %{text:.1f}", textposition="inside")
        fig.update_layout(height=520, xaxis_range=[0, 100], plot_bgcolor="white")
        return fig

    @render_widget
    def plot_desig_regional():
        df_desig = bases_rv()["df_desig"]
        df_reg = (
            df_desig.filter(pl.col("nivel").is_in(["1", "2"]))
            .sort(["territorio", "ano"])
            .to_pandas()
        )
        fig = px.line(
            df_reg,
            x="ano",
            y="razao_topo10_base10",
            color="territorio",
            markers=True,
            color_discrete_map={
                "Brasil": COR_BASE,
                "Nordeste": COR_DESTAQUE,
                "Norte": "#F59E0B",
                "Sudeste": COR_COMPLEMENTAR,
                "Sul": "#60A5FA",
                "Centro-Oeste": "#64748B",
            },
            labels={
                "ano": "Ano",
                "razao_topo10_base10": "Razão (Renda 10% Ricos / 10% Pobres)",
                "territorio": "Território",
            },
            title="Quantas Vezes os 10% Mais Ricos Ganham em Relação aos 10% Mais Pobres",
        )
        fig.update_traces(line=dict(width=2.6), marker=dict(size=7))
        fig.update_xaxes(dtick=1)
        fig.update_layout(height=540, plot_bgcolor="white")
        return fig

    # --------------------------------------------------------------------------
    # ABA 5: PANORAMA DOS 27 ESTADOS (LARGURA TOTAL)
    # --------------------------------------------------------------------------
    @render_widget
    def plot_ranking_uf():
        df_sm = bases_rv()["df_sm"]
        ano_sel = int(input.ano_estados())
        regs_ativas = list(input.regioes_filtro_uf())

        df_est = (
            df_sm.filter(
                (pl.col("nivel") == "3")
                & (pl.col("ano") == ano_sel)
                & (pl.col("categoria").is_in(FAIXAS_ATE_1SM))
            )
            .with_columns(pl.col("cod_territorio").str.slice(0, 1).replace(MAPA_REGIAO).alias("regiao"))
            .filter(pl.col("regiao").is_in(regs_ativas))
            .group_by("territorio")
            .agg(pl.col("percentual").sum().round(1).alias("pct_ate_1sm"))
            .sort("pct_ate_1sm", descending=False)
            .to_pandas()
        )

        fig = px.bar(
            df_est,
            x="pct_ate_1sm",
            y="territorio",
            orientation="h",
            text="pct_ate_1sm",
            color="pct_ate_1sm",
            color_continuous_scale=["#93C5FD", COR_COMPLEMENTAR, COR_DESTAQUE, "#9A3412"],
            labels={"pct_ate_1sm": "% com até 1 SM", "territorio": ""},
            title=f"% da População Vivendo com até 1 Salário Mínimo por Estado ({ano_sel})",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(height=740, xaxis_range=[0, 95], coloraxis_showscale=False, plot_bgcolor="white")
        return fig

    @render_widget
    def plot_butterfly():
        df_cons = bases_rv()["df_consolidado"]
        ano_sel = int(input.ano_estados())
        regs_ativas = list(input.regioes_filtro_uf())

        df_bf = (
            df_cons.filter((pl.col("nivel") == "3") & (pl.col("ano") == ano_sel))
            .with_columns(pl.col("cod_territorio").str.slice(0, 1).replace(MAPA_REGIAO).alias("regiao"))
            .filter(pl.col("regiao").is_in(regs_ativas))
            .sort("pct_trab", descending=False)
            .to_pandas()
        )

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=df_bf["territorio"],
                x=-df_bf["pct_aux"],
                name="Programas Sociais / Auxílios (%)",
                orientation="h",
                marker_color=COR_DESTAQUE,
                text=[f"{v:.1f}%" for v in df_bf["pct_aux"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Com Auxílios: %{text}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                y=df_bf["territorio"],
                x=df_bf["pct_trab"],
                name="Renda do Trabalho (%)",
                orientation="h",
                marker_color=COR_BASE,
                text=[f"{v:.1f}%" for v in df_bf["pct_trab"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Com Trabalho: %{text}<extra></extra>",
            )
        )
        fig.update_layout(
            title=f"População (14+) com Auxílios vs. Renda do Trabalho ({ano_sel})",
            barmode="relative",
            height=740,
            xaxis=dict(
                range=[-55, 85],
                tickvals=[-40, -20, 0, 20, 40, 60, 80],
                ticktext=["40%", "20%", "0%", "20%", "40%", "60%", "80%"],
                title="% da População de 14 anos ou mais",
            ),
            yaxis=dict(title=""),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            plot_bgcolor="white",
        )
        return fig

    @render_widget
    def plot_quadrantes():
        df_sm = bases_rv()["df_sm"]
        df_pop14 = bases_rv()["df_pop14"]
        ano_sel = int(input.ano_estados())
        regs_ativas = list(input.regioes_filtro_uf())

        df_ate_1sm = (
            df_sm.filter(pl.col("categoria").is_in(FAIXAS_ATE_1SM) & (pl.col("ano") == ano_sel))
            .group_by(["nivel", "cod_territorio", "territorio"])
            .agg(pl.col("percentual").sum().round(1).alias("pct_ate_1sm"))
        )

        df_quad_all = df_pop14.filter(pl.col("ano") == ano_sel).join(
            df_ate_1sm.select(["cod_territorio", "pct_ate_1sm"]),
            on="cod_territorio",
            how="inner",
        )

        df_quad_ufs = (
            df_quad_all.filter(pl.col("nivel") == "3")
            .with_columns(pl.col("cod_territorio").str.slice(0, 1).replace(MAPA_REGIAO).alias("regiao"))
            .filter(pl.col("regiao").is_in(regs_ativas))
            .to_pandas()
        )

        br_ref = df_quad_all.filter(pl.col("nivel") == "1").row(0, named=True)
        media_ocup_br = br_ref["taxa_ocupacao"]
        media_1sm_br = br_ref["pct_ate_1sm"]

        fig = px.scatter(
            df_quad_ufs,
            x="taxa_ocupacao",
            y="pct_ate_1sm",
            size="pop_14_mais",
            color="regiao",
            text="territorio",
            size_max=36,
            color_discrete_map={
                "Nordeste": COR_DESTAQUE,
                "Norte": "#F59E0B",
                "Sudeste": COR_BASE,
                "Sul": COR_COMPLEMENTAR,
                "Centro-Oeste": "#60A5FA",
            },
            labels={
                "taxa_ocupacao": "Taxa de Ocupação (% da população 14+ trabalhando)",
                "pct_ate_1sm": "% da População Vivendo com até 1 Salário Mínimo",
                "regiao": "Região",
                "pop_14_mais": "População 14+ (Milhões)",
            },
            title=f"Quadrantes Socioeconômicos: Ocupação vs. Renda de até 1 Salário Mínimo ({ano_sel})",
        )
        fig.update_traces(textposition="top center", textfont=dict(size=10))
        fig.add_vline(
            x=media_ocup_br,
            line_dash="dash",
            line_color="#64748B",
            annotation_text=f"Média Brasil ({media_ocup_br:.1f}%)",
            annotation_position="top right",
        )
        fig.add_hline(
            y=media_1sm_br,
            line_dash="dash",
            line_color="#64748B",
            annotation_text=f"Média Brasil ({media_1sm_br:.1f}%)",
            annotation_position="bottom right",
        )
        fig.update_layout(height=660, plot_bgcolor="white")
        return fig

    # --------------------------------------------------------------------------
    # ABA 6: DINÂMICA TEMPORAL (SLOPEGRAPH & MAPA DE CALOR)
    # --------------------------------------------------------------------------
    @render_widget
    def plot_slopegraph():
        df_pop14 = bases_rv()["df_pop14"]
        anos_ocup = sorted(df_pop14["ano"].unique().to_list())
        ano_ini, ano_fim = anos_ocup[0], anos_ocup[-1]

        df_slope = (
            df_pop14.filter((pl.col("nivel") == "3") & (pl.col("ano").is_in([ano_ini, ano_fim])))
            .pivot(on="ano", index=["cod_territorio", "territorio"], values="taxa_ocupacao")
            .rename({str(ano_ini): "ini", str(ano_fim): "fim"})
            .drop_nulls()
            .with_columns(
                (pl.col("fim") - pl.col("ini")).round(1).alias("variacao"),
                pl.col("cod_territorio").str.slice(0, 1).replace(MAPA_REGIAO).alias("regiao"),
            )
            .sort("fim")
        )

        rows = list(df_slope.iter_rows(named=True))
        modo = input.modo_slope()

        if modo == "todos":
            ufs_ativas = {r["territorio"] for r in rows}
        elif modo == "regiao":
            reg_alvo = input.regiao_slope()
            ufs_ativas = {r["territorio"] for r in rows if r["regiao"] == reg_alvo}
        elif modo == "custom":
            ufs_ativas = set(input.ufs_slope_custom())
        else:
            candidatos = (
                df_slope.sort("variacao", descending=True).head(4)["territorio"].to_list()
                + df_slope.sort("variacao").head(3)["territorio"].to_list()
                + [df_slope["territorio"][0], df_slope["territorio"][-1], "Paraíba", "São Paulo"]
            )
            ufs_ativas = set()
            ys_esq, ys_dir = [], []
            for uf in candidatos:
                r = df_slope.filter(pl.col("territorio") == uf).row(0, named=True)
                if all(abs(r["ini"] - y) >= 1.1 for y in ys_esq) and all(
                    abs(r["fim"] - y) >= 1.1 for y in ys_dir
                ):
                    ufs_ativas.add(uf)
                    ys_esq.append(r["ini"])
                    ys_dir.append(r["fim"])

        fig = go.Figure()
        for r in rows:
            uf = r["territorio"]
            v_ini, v_fim, delta = r["ini"], r["fim"], r["variacao"]
            ativo = uf in ufs_ativas
            cor_ativa = COR_COMPLEMENTAR if delta > 1.5 else (COR_DESTAQUE if delta < -1.5 else COR_BASE)

            fig.add_trace(
                go.Scatter(
                    x=[str(ano_ini), str(ano_fim)],
                    y=[v_ini, v_fim],
                    mode="lines+markers+text" if ativo else "lines+markers",
                    line=dict(color=cor_ativa if ativo else "#E2E8F0", width=2.8 if ativo else 1.2),
                    marker=dict(size=8 if ativo else 5),
                    opacity=1.0 if ativo else 0.45,
                    text=[f"{uf} ({v_ini:.1f}%)", f"{uf} ({v_fim:.1f}%)"] if ativo else None,
                    textposition=["middle left", "middle right"],
                    textfont=dict(size=11),
                    name=uf,
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{uf} ({r['regiao']})</b><br>"
                        f"{ano_ini}: {v_ini:.1f}%<br>"
                        f"{ano_fim}: {v_fim:.1f}%<br>"
                        f"Variação: {delta:+.1f} p.p.<extra></extra>"
                    ),
                )
            )

        y_min = float(min(df_slope["ini"].min(), df_slope["fim"].min())) - 3.0
        y_max = float(max(df_slope["ini"].max(), df_slope["fim"].max())) + 3.0

        fig.update_layout(
            title=f"Evolução da Taxa de Ocupação (% da população 14+ trabalhando) — {ano_ini} vs. {ano_fim}",
            yaxis=dict(title="% Efetivamente Trabalhando", range=[y_min, y_max]),
            xaxis=dict(range=[-0.42, 1.42], tickfont=dict(size=14)),
            height=680,
            plot_bgcolor="white",
        )
        return fig

    @render_widget
    def plot_heatmap():
        df_sm = bases_rv()["df_sm"]
        df_hm = (
            df_sm.filter((pl.col("nivel") == "3") & (pl.col("categoria").is_in(FAIXAS_ATE_1SM)))
            .group_by(["territorio", "ano"])
            .agg(pl.col("percentual").sum().round(1).alias("pct_ate_1sm"))
            .sort(["territorio", "ano"])
        )

        anos_ordenados = sorted(df_hm["ano"].unique().to_list())
        cols_anos = [str(a) for a in anos_ordenados]
        ultimo_ano = anos_ordenados[-1]

        ordem_ufs_hm = (
            df_hm.filter(pl.col("ano") == ultimo_ano)
            .sort("pct_ate_1sm", descending=True)["territorio"]
            .to_list()
        )

        matriz_hm = (
            df_hm.pivot(on="ano", index="territorio", values="pct_ate_1sm")
            .select(["territorio"] + cols_anos)
            .with_columns(pl.col("territorio").cast(pl.Enum(ordem_ufs_hm)))
            .sort("territorio")
            .to_pandas()
            .set_index("territorio")
        )

        fig = px.imshow(
            matriz_hm,
            x=cols_anos,
            y=matriz_hm.index,
            text_auto=".0f",
            aspect="auto",
            color_continuous_scale=["#EFF6FF", "#93C5FD", COR_COMPLEMENTAR, COR_DESTAQUE, "#9A3412"],
            labels=dict(x="Ano", y="Estado (UF)", color="% até 1 SM"),
            title="Mapa de Calor Temporal: % da População Vivendo com até 1 Salário Mínimo por Estado",
        )
        fig.update_xaxes(type="category")
        fig.update_layout(height=760)
        return fig

    # --------------------------------------------------------------------------
    # ABA 7: EXPLORAÇÃO TABULAR & DOWNLOAD (CSV / PARQUET)
    # --------------------------------------------------------------------------
    @reactive.calc
    def tabela_filtrada_export() -> pl.DataFrame:
        bases = bases_rv()
        chave = input.dataset_export()
        mapa_bases = {
            "consolidado": bases["df_consolidado"],
            "sm": bases["df_sm"],
            "desigualdade": bases["df_desig"],
            "fontes": bases["df_fontes"],
            "ocupacao": bases["df_ocup"],
        }
        df = mapa_bases[chave]

        ano_min, ano_max = input.export_anos()
        df = df.filter((pl.col("ano") >= ano_min) & (pl.col("ano") <= ano_max))

        terrs_sel = list(input.export_territorios())
        if terrs_sel:
            df = df.filter(pl.col("territorio").is_in(terrs_sel))

        return df

    @render.text
    def titulo_tabela_export():
        df = tabela_filtrada_export()
        return f"Pré-visualização ({df.height:,} registros × {df.width} colunas)"

    @render.data_frame
    def tabela_preview():
        return render.DataGrid(
            tabela_filtrada_export().to_pandas(),
            filters=True,
            height="580px",
        )

    @render.download(filename=lambda: f"pnad_ibge_{input.dataset_export()}.csv")
    def download_csv():
        yield "\ufeff" + tabela_filtrada_export().write_csv()

    @render.download(filename=lambda: f"pnad_ibge_{input.dataset_export()}.parquet")
    def download_parquet():
        buf = io.BytesIO()
        tabela_filtrada_export().write_parquet(buf)
        yield buf.getvalue()


app = App(app_ui, server)