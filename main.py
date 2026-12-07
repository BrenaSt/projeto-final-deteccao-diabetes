"""Ponto de entrada do Projeto Final (detecção de diabetes por espectroscopia).

  python main.py eda                                         # análise exploratória -> reports/eda/
  python main.py tratamento                                  # efeito do tratamento -> reports/tratamento/
  python main.py treinar --modelos logistica svm_derivada    # validação cruzada agrupada 5x3 (usa config.HP)
  python main.py treinar --modelos tabpfn [--tabpfn-pca 50] # modelo pré-treinado (requirements-extra.txt)
  python main.py ajustar --modelos logistica                 # ajuste de hiperparâmetros (grades em src/ajuste.py)
  python main.py prever --modelos logistica svm_derivada     # treino final + submissions/submission_<modelos>.csv
  python main.py ensemble --modelos logistica tabpfn [--sufixo _x]  # usa as previsões OOF já salvas
  python main.py ensemble --modelos a b c d --combinacoes   # compara TODAS as combinações (>= 2 modelos)
  (opções globais: --sem-hp ignora config.HP | --sem-faixa remove a faixa suspeita 1900-2300 | --excluir A B remove outra faixa)
  python main.py tudo                                        # treina todos, compara todos os ensembles e mostra a tabela
  python main.py comparar                                    # tabela com os modelos já avaliados + melhores ensembles
  (opções: --repeticoes N  --epocas N  --tentativas N  --dispositivo auto|cpu|cuda)
"""
import argparse
import json
import warnings

from src import config

MODELOS = ["cnn1d", "logistica", "svm_derivada", "extratrees", "tabpfn", "tabicl"]   # tabpfn e tabicl: requirements-extra.txt
PADRAO = MODELOS
ESTABILIDADE = ["logistica", "svm_derivada", "extratrees", "tabpfn", "tabicl"]   # estabilidade: sem a CNN (lenta)
TUDO = MODELOS


def _tabela(resultados):
    cols = ["f1_macro", "auc", "recall_diabetes", "recall_controle"]
    print(f"\n{'modelo':<40}" + "".join(f"{c:>20}" for c in cols))
    for r in resultados:
        vc = r["validacao_cruzada"]
        print(f"{r['modelo']:<40}" + "".join(f"{vc[c]['media']:>13.3f} ±{vc[c]['desvio']:.3f}" for c in cols))


def _hp(args):
    """HP efetivo: config.HP (ou vazio com --sem-hp), mais a faixa excluída (--excluir) em todos os modelos."""
    import copy
    hp = {} if args.sem_hp else copy.deepcopy(config.HP)
    if args.sem_faixa:
        for n in MODELOS:
            hp.setdefault(n, {})["excluir"] = [config.FAIXA_SUSPEITA]
    if args.excluir:
        for n in MODELOS:
            hp.setdefault(n, {})["excluir"] = [tuple(args.excluir)]
    return hp


def _combinacoes(modelos, y, tamanho_min, sufixo):
    """Avalia todas as combinações de modelos (média das previsões OOF) e salva o ranking em CSV."""
    import itertools

    import pandas as pd
    from src.evaluation import avaliar_ensemble
    linhas = []
    for k in range(tamanho_min, len(modelos) + 1):
        for c in itertools.combinations(modelos, k):
            vc = avaliar_ensemble(list(c), y)["validacao_cruzada"]
            linhas.append({"combinacao": "+".join(c), "n": k, "f1_macro": vc["f1_macro"]["media"],
                           "f1_desvio": vc["f1_macro"]["desvio"], "auc": vc["auc"]["media"],
                           "recall_diabetes": vc["recall_diabetes"]["media"],
                           "recall_controle": vc["recall_controle"]["media"]})
    df = pd.DataFrame(linhas).sort_values(["f1_macro", "auc"], ascending=False)
    config.DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DIR_RELATORIOS / f"ensembles_combinacoes{sufixo}.csv", index=False)
    print(f"\n{len(df)} combinações de ensemble avaliadas. Top 10:")
    print(df.head(10).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Pior: {df.iloc[-1]['combinacao']} (F1 {df.iloc[-1]['f1_macro']:.3f}). Tabela completa: {config.DIR_RELATORIOS / f'ensembles_combinacoes{sufixo}.csv'}")
    print("Cuidado: a melhor de tantas combinações está inflada pela escolha. Diferenças menores que o desvio "
          f"(≈{df['f1_desvio'].median():.2f}) são empate: prefira a combinação mais simples ou mais diversa.")


def _comparar(nomes, sufixo, todos=False):
    """Tabela dos modelos (do melhor F1 ao pior) e o topo do ranking de ensembles, se existir."""
    pasta = config.DIR_RELATORIOS
    if todos:
        arqs = sorted(pasta.glob("*_metricas.json"))
    elif nomes:
        arqs = [pasta / f"{n}_metricas.json" for n in nomes]
    else:
        arqs = [pasta / f"{n}{sufixo}_metricas.json" for n in TUDO]
    res = [json.loads(a.read_text()) for a in arqs if a.exists()]
    res.sort(key=lambda r: -r["validacao_cruzada"]["f1_macro"]["media"])
    _tabela(res)
    csv = pasta / f"ensembles_combinacoes{sufixo}.csv"
    if csv.exists() and not nomes:
        import pandas as pd
        df = pd.read_csv(csv)
        print(f"\nMelhores ensembles ({csv.name}, {len(df)} combinações):")
        print(df.head(5).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    p = argparse.ArgumentParser(description="Detecção de diabetes por espectroscopia")
    p.add_argument("etapa", choices=["eda", "tratamento", "treinar", "ajustar", "prever", "ensemble", "comparar", "tudo", "estabilidade"])
    p.add_argument("--modelos", nargs="+", default=None,
                   help="cnn1d logistica svm_derivada extratrees tabpfn tabicl (no ensemble, também nomes com sufixo, ex.: tabpfn_sf)")
    p.add_argument("--combinacoes", action="store_true",
                   help="ensemble: avalia TODAS as combinações (>= --tamanho-min modelos) dos --modelos e ranqueia")
    p.add_argument("--tamanho-min", type=int, default=2, help="ensemble --combinacoes: menor nº de modelos por combinação")
    p.add_argument("--todos", action="store_true", help="comparar: lista todos os *_metricas.json, do melhor F1 ao pior")
    p.add_argument("--sem-hp", action="store_true", help="ignora config.HP: usa os padrões do código")
    p.add_argument("--particoes", type=int, nargs="+", default=[7, 123, 2024],
                   help="estabilidade: sementes das NOVAS partições dos folds (a oficial, 42, já existe)")
    p.add_argument("--sem-faixa", action="store_true", help="remove a faixa suspeita 1900-2300 cm-1 de TODOS os modelos (o padrão é mantê-la)")
    p.add_argument("--excluir", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                   help="remove a faixa MIN..MAX (cm-1) de TODOS os modelos, ex.: --excluir 1900 2300")
    p.add_argument("--repeticoes", type=int, default=None, help="repetições da CV 5-fold (treinar: 3; ajustar: 1)")
    p.add_argument("--epocas", type=int, default=60)
    p.add_argument("--sufixo", default="", help="acrescenta ao nome dos arquivos salvos (não sobrescreve o resultado oficial)")
    p.add_argument("--n-sementes", type=int, default=5, help="sementes das redes no treino final (prever)")
    p.add_argument("--sementes-cv", type=int, default=1, help="sementes das redes em cada fold do treinar (1 = como até agora)")
    p.add_argument("--tentativas", type=int, default=12, help="configurações sorteadas no ajuste (cnn1d)")
    p.add_argument("--tabpfn-pca", type=int, default=50, help="componentes do PCA antes do TabPFN (0 = sem PCA)")
    p.add_argument("--dispositivo", choices=["auto", "cpu", "cuda"], default="auto",
                   help="auto = GPU se o PyTorch enxergar uma; cpu/cuda forçam")
    args = p.parse_args()
    if args.modelos is None:
        args.modelos = TUDO if args.etapa == "tudo" else ESTABILIDADE if args.etapa == "estabilidade" else PADRAO
    if args.etapa in ("treinar", "ajustar", "prever", "estabilidade"):
        ruins = [n for n in args.modelos if n not in MODELOS]
        if ruins:
            p.error(f"modelo(s) desconhecido(s): {', '.join(ruins)}. Opções: {', '.join(MODELOS)}")
    warnings.filterwarnings("ignore")

    if args.etapa == "eda":
        from src import eda
        print(json.dumps(eda.executar(), indent=2, ensure_ascii=False))
        return
    if args.etapa == "tratamento":
        from src import tratamento
        print(json.dumps(tratamento.executar(), indent=2, ensure_ascii=False))
        return
    if args.etapa == "prever":
        from src.predict import prever
        prever(args.modelos, n_sementes=args.n_sementes, epocas=args.epocas, dispositivo=args.dispositivo,
               tabpfn_pca=args.tabpfn_pca, hp=_hp(args), sufixo=args.sufixo)
        return
    if args.etapa == "ajustar":
        from src.ajuste import executar
        for n in args.modelos:
            executar(n, tentativas=args.tentativas, repeticoes=args.repeticoes or 1,
                     epocas=args.epocas, dispositivo=args.dispositivo)
        return
    from src.data import carregar_treino
    from src.evaluation import avaliar_ensemble, validar
    X, y, _, _ = carregar_treino()
    if args.etapa == "treinar":
        from src.models import fabricas
        fab = fabricas(epocas=args.epocas, sementes=(42, 101, 202, 303, 404)[:args.sementes_cv], dispositivo=args.dispositivo,
                      tabpfn_pca=args.tabpfn_pca, hp=_hp(args))
        if any(n in ("cnn1d", "tabpfn") for n in args.modelos):
            import torch
            print(f"PyTorch {torch.__version__} | GPU disponível: {torch.cuda.is_available()} | --dispositivo {args.dispositivo}")
        _tabela([validar(n + args.sufixo, fab[n], X, y, repeticoes=args.repeticoes or 3) for n in args.modelos])
    elif args.etapa == "ensemble" and args.combinacoes:
        _combinacoes(args.modelos, y, args.tamanho_min, args.sufixo)
    elif args.etapa == "ensemble":
        res = avaliar_ensemble(args.modelos, y)
        nome = "ensemble_" + "+".join(args.modelos) + args.sufixo
        (config.DIR_RELATORIOS / f"{nome}_metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        _tabela([res])
    elif args.etapa == "estabilidade":
        from src import estabilidade
        from src.models import fabricas
        fab = fabricas(epocas=args.epocas, sementes=(42, 101, 202, 303, 404)[:args.sementes_cv], dispositivo=args.dispositivo,
                       tabpfn_pca=args.tabpfn_pca, hp={})
        estabilidade.executar(args.modelos, fab, X, y, args.particoes, args.sufixo)
    elif args.etapa == "tudo":
        from src.models import fabricas
        try:
            import torch
            print(f"PyTorch {torch.__version__} | GPU disponível: {torch.cuda.is_available()}")
        except ImportError:
            pass
        print(f"Modelos: {', '.join(args.modelos)} | tratamento e parâmetros padrão do código (config.HP é ignorado)")
        args.sem_hp = True
        fab = fabricas(epocas=args.epocas, sementes=(42, 101, 202, 303, 404)[:args.sementes_cv], dispositivo=args.dispositivo,
                       tabpfn_pca=args.tabpfn_pca, hp=_hp(args))
        for n in args.modelos:
            validar(n + args.sufixo, fab[n], X, y, repeticoes=args.repeticoes or 3)
        _combinacoes([n + args.sufixo for n in args.modelos], y, 2, args.sufixo)
        _comparar([n + args.sufixo for n in args.modelos], args.sufixo)
    else:
        _comparar(None, args.sufixo, todos=args.todos)


if __name__ == "__main__":
    main()
