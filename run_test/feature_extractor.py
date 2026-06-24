import ipaddress
from urllib.parse import urlsplit


FEATURE_NAMES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "Domain_registeration_length",
    "Favicon",
    "port",
    "HTTPS_token",
    "Request_URL",
    "URL_of_Anchor",
    "Links_in_tags",
    "SFH",
    "Submitting_to_email",
    "Abnormal_URL",
    "Redirect",
    "on_mouseover",
    "RightClick",
    "popUpWidnow",
    "Iframe",
    "age_of_domain",
    "DNSRecord",
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report",
]

SHORTENER_DOMAINS = {
    "bit.ly",
    "goo.gl",
    "tinyurl.com",
    "ow.ly",
    "t.co",
    "is.gd",
    "buff.ly",
    "adf.ly",
    "cutt.ly",
    "rb.gy",
    "soo.gd",
    "s2r.co",
    "clicky.me",
    "shorturl.at",
}


def _normalize_url(raw_url: str) -> str:
    candidate = raw_url.strip()
    if "://" not in candidate:
        candidate = f"http://{candidate}"
    return candidate


def _is_ip_host(hostname: str) -> bool:
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _hostname_parts(hostname: str):
    return [part for part in hostname.split(".") if part]


def extract_features(raw_url: str, defaults):
    url = _normalize_url(raw_url)
    parsed = urlsplit(url)
    hostname = (parsed.hostname or "").lower()
    parts = _hostname_parts(hostname)

    values = list(defaults)
    reasons = []

    # 1) having_IP_Address
    if hostname and _is_ip_host(hostname):
        values[0] = 1
        reasons.append("URL 使用了 IP 地址而非域名")
    else:
        values[0] = -1

    # 2) URL_Length
    url_len = len(url)
    if url_len < 54:
        values[1] = -1
    elif url_len <= 75:
        values[1] = 0
        reasons.append("URL 长度中等（54-75）")
    else:
        values[1] = 1
        reasons.append("URL 过长（>75）")

    # 3) Shortining_Service
    if hostname in SHORTENER_DOMAINS:
        values[2] = 1
        reasons.append("检测到短链服务域名")
    else:
        values[2] = -1

    # 4) having_At_Symbol
    if "@" in url:
        values[3] = 1
        reasons.append("URL 中包含 '@' 字符")
    else:
        values[3] = -1

    # 5) double_slash_redirecting (after protocol part)
    protocol_pos = url.find("://")
    tail = url[protocol_pos + 3 :] if protocol_pos != -1 else url
    if "//" in tail:
        values[4] = 1
        reasons.append("URL 路径中存在额外的 '//' 片段")
    else:
        values[4] = -1

    # 6) Prefix_Suffix
    if "-" in hostname:
        values[5] = 1
        reasons.append("域名中包含 '-' 符号")
    else:
        values[5] = -1

    # 7) having_Sub_Domain
    if len(parts) <= 2:
        values[6] = -1
    elif len(parts) == 3:
        values[6] = 0
        reasons.append("检测到 1 层子域名")
    else:
        values[6] = 1
        reasons.append("检测到多层子域名")

    # 8) SSLfinal_State (URL-level approximation)
    if parsed.scheme == "https":
        values[7] = -1
    else:
        values[7] = 1
        reasons.append("URL 未使用 HTTPS")

    # 11) port
    if parsed.port is None:
        values[10] = -1
    else:
        is_standard = (parsed.scheme == "http" and parsed.port == 80) or (
            parsed.scheme == "https" and parsed.port == 443
        )
        if is_standard:
            values[10] = -1
        else:
            values[10] = 1
            reasons.append("使用了非常规端口")

    # 12) HTTPS_token
    if "https" in hostname.replace("https://", ""):
        values[11] = 1
        reasons.append("域名中包含可疑 'https' 字符串")
    else:
        values[11] = -1

    # 19) Redirect (URL-only approximation)
    redirect_count = tail.count("//")
    values[18] = 1 if redirect_count > 1 else 0
    if values[18] == 1:
        reasons.append("URL 结构疑似存在重定向链")

    calculated_indexes = {0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 18}
    calculated_features = [
        {"index": i, "name": FEATURE_NAMES[i], "value": int(values[i])}
        for i in sorted(calculated_indexes)
    ]

    return values, reasons, calculated_features
