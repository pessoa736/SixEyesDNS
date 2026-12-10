"""Nomes no formato de infraestrutura real, fora do Tranco, pontuados pelos checkpoints.

O teste do v3 mede o FPR em domínios registráveis do top-30.000 do Tranco
(``google.com``, ``bbc.co.uk``). Um log DNS real também tem nomes de máquina:
reversas, registros de serviço, CDNs, nuvem e consultas de reputação. Os nomes
abaixo foram **montados a partir de formatos públicos** desses serviços, não
capturados de tráfego; servem para mostrar o limite do modelo, não para estimar
uma taxa. Como não vêm do Tranco, podem ser versionados.

``python -m source.robustness`` grava ``infra_check.csv`` com o score e o
veredito de cada checkpoint, no limiar gravado nele.
"""

from __future__ import annotations

from .features import VALID_DOMAIN, extract_features, normalize_domain
from .scoring import LoadedModel

# (categoria, formato, nome)
INFRA: tuple[tuple[str, str, str], ...] = (
    ("infraestrutura", "reversa IPv4 fora do laboratório", "23.11.210.54.in-addr.arpa"),
    ("infraestrutura", "lista de bloqueio por DNS (Spamhaus)", "23.11.210.54.zen.spamhaus.org"),
    ("infraestrutura", "política de e-mail DMARC", "_dmarc.ufrn.br"),
    ("infraestrutura", "SRV do Active Directory", "_ldap._tcp.dc._msdcs.campus.ufrn.br"),
    ("infraestrutura", "CDN Akamai", "e3528.dscg.akamaiedge.net"),
    ("infraestrutura", "CDN do YouTube", "rr4---sn-bg0eznek.googlevideo.com"),
    ("infraestrutura", "CDN CloudFront", "d3c4a7b9e1f2k8.cloudfront.net"),
    ("infraestrutura", "nome público de máquina EC2", "ec2-54-210-11-23.compute-1.amazonaws.com"),
    ("infraestrutura", "balanceador ELB da AWS",
     "internal-api-prod-1234567890.us-east-1.elb.amazonaws.com"),
    ("infraestrutura", "bucket S3", "meu-bucket-logs-2026.s3.sa-east-1.amazonaws.com"),
    ("infraestrutura", "Azure Front Door", "afd-prod-eus-7f3a9b.azurefd.net"),
    ("infraestrutura", "servidor de vídeo da Netflix", "ipv4-c072-for001-ix.1.oca.nflxvideo.net"),
    ("infraestrutura", "push da Apple", "17-courier.push.apple.com"),
    ("infraestrutura", "mídia do WhatsApp", "mmg.whatsapp.net"),
    ("reputação por DNS", "consulta de reputação McAfee GTI",
     "0.0.0.0.1.0.0.4e.13cbtnfnsnodxyzn7aj8yaw8n6.avqs.mcafee.com"),
    ("reputação por DNS", "consulta de reputação Sophos",
     "3a7bd3e2360a3d29eea436fcfb7e44c735d117c4.sxl4.sophosxl.net"),
    ("UFRN", "portal", "portal.ufrn.br"),
    ("UFRN", "SIGAA", "sigaa.ufrn.br"),
    ("UFRN", "eventos", "sigeventos.ufrn.br"),
    ("UFRN", "autenticação", "autenticacao.ufrn.br"),
    ("UFRN", "site da ECT", "www.ect.ufrn.br"),
    ("UFRN", "ambiente virtual do IMD", "ava.imd.ufrn.br"),
    ("serviço popular com subdomínio", "Microsoft Teams", "teams.microsoft.com"),
    ("serviço popular com subdomínio", "login do gov.br", "sso.acesso.gov.br"),
    ("serviço popular com subdomínio", "YouTube", "www.youtube.com"),
    ("serviço popular com subdomínio", "API do GitHub", "api.github.com"),
    ("serviço popular com subdomínio", "arquivos do GitHub", "raw.githubusercontent.com"),
    ("serviço popular com subdomínio", "CDN do Discord", "cdn.discordapp.com"),
    ("serviço popular com subdomínio", "Mercado Livre", "www.mercadolivre.com.br"),
    ("serviço popular com subdomínio", "Spotify", "open.spotify.com"),
)
CATEGORIES = ("infraestrutura", "reputação por DNS", "UFRN", "serviço popular com subdomínio")


def infra_rows(name: str, seed: str, loaded: LoadedModel, threshold: float
               ) -> list[dict[str, object]]:
    """Score e veredito de cada nome de ``INFRA`` para um checkpoint."""
    domains = [normalize_domain(domain) for _, _, domain in INFRA]
    rows = [{k: str(v) for k, v in extract_features(d).items()} for d in domains]
    scores = loaded.score(rows)
    return [
        {"system": name, "seed": seed, "category": category, "kind": kind, "domain": domain,
         "length": len(domain), "score": float(score), "threshold": threshold,
         "verdict": "suspeita" if score > threshold else "normal"}
        for (category, kind, _), domain, score in zip(INFRA, domains, scores)
    ]


def check_list() -> None:
    """Falha se a lista tiver nome inválido, repetido ou categoria fora de ``CATEGORIES``."""
    seen: set[str] = set()
    for category, _, domain in INFRA:
        name = normalize_domain(domain)
        if category not in CATEGORIES:
            raise ValueError(f"categoria desconhecida: {category}")
        if not VALID_DOMAIN.fullmatch(name):
            raise ValueError(f"nome inválido: {domain}")
        if name in seen:
            raise ValueError(f"nome repetido: {domain}")
        seen.add(name)
