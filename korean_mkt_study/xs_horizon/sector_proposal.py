# -*- coding: utf-8 -*-
"""xs_horizon/sector_proposal.py — U300(12-03) 중 와이드버스 밖 86종목의 섹터 제안 + 현재 와이드버스 섹터 vs KRX 업종 (케인 2026-12-06).

    cd korean_mkt_study && python3 xs_horizon/sector_proposal.py

제안 섹터·사업 메모는 클로이가 회사 지식으로 적은 **추정**이다 (확신도 표시). 케인 확정 전까지 LLV 에 넣지 않는다.
산출: out/stage5/sector_new86.csv · sector_widebus.csv · sector_crosstab.csv
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
KMS = HERE.parent
sys.path.insert(0, str(KMS)); sys.path.insert(0, "/Users/kane.youn/Dev/StoLab/LongLiveVault"); sys.path.insert(0, str(HERE))
import kms_data as K  # noqa: E402
from build_panel import SECTOR_SKIP_CODES  # noqa: E402
from stolab_data.core_tickers import TICKER_LIST  # noqa: E402
from stolab_data.extend_tickers import EXTEND_LIST  # noqa: E402

# 티커: (제안 섹터, 사업 메모, 확신도)  — 클로이 추정
P = {
 "263860": ("IT서비스", "네트워크 접근제어(NAC) 보안 SW", "높음"),
 "053800": ("IT서비스", "백신·보안 SW", "높음"),
 "356680": ("IT서비스", "VPN·네트워크 보안 장비", "보통"),
 "100790": ("금융.증권", "벤처캐피털 (투자회사 — 증권 묶음이 가장 가까움)", "보통"),
 "356860": ("반도체.후공", "메모리 모듈용 PCB", "보통"),
 "006340": ("에너지.전송", "전력·통신 전선", "높음"),
 "090710": ("로봇", "협동·서비스 로봇", "높음"),
 "267850": ("IT서비스", "그룹 계열 SI", "높음"),
 "456010": ("반도체.기타", "보안 반도체 칩(PUF)", "보통"),
 "042510": ("IT서비스", "인증·보안 SW", "높음"),
 "347700": ("소재.금속", "항공우주용 특수합금 소재 공급 (확인 필요)", "낮음"),
 "261780": ("바이오.신물질", "사업 확인 필요 (KRX 일반서비스)", "낮음"),
 "069540": ("인터넷통신", "광통신 부품", "보통"),
 "104620": ("기타", "여행사", "보통"),
 "282720": ("에너지.생산", "신재생 발전·전기공사 (확인 필요)", "낮음"),
 "092870": ("반도체.장비", "메모리 테스터", "높음"),
 "002990": ("건설", "종합건설", "높음"),
 "126340": ("에너지.보관", "슈퍼커패시터·연료전지 부품", "보통"),
 "060720": ("생활.가전", "스마트폰 힌지·기구 부품", "낮음"),
 "281820": ("반도체.장비", "CMP·세정 장비", "높음"),
 "443670": ("IT서비스", "SW 라이선스 유통·클라우드", "보통"),
 "290550": ("생활.가전", "디스플레이용 연성회로기판(FPCB)", "낮음"),
 "064290": ("반도체.장비", "반도체·2차전지 외관 검사장비", "높음"),
 "327260": ("인터넷통신", "RF·광통신 부품 패키지", "보통"),
 "089890": ("반도체.장비", "반도체 레이저 장비", "보통"),
 "001820": ("반도체.기타", "MLCC·콘덴서", "보통"),
 "253590": ("반도체.장비", "SSD·메모리 테스터", "높음"),
 "024840": ("소재.금속", "구리 소재·전선용 동선", "보통"),
 "125490": ("자동차소부장", "알루미늄 다이캐스팅 부품", "보통"),
 "491000": ("바이오.의료기기", "복강경 수술 기구", "높음"),
 "144960": ("반도체.장비", "플라즈마 전원 장치", "높음"),
 "475150": ("에너지.생산", "풍력·연료전지 등 재생에너지 개발", "높음"),
 "119850": ("에너지.생산", "비상발전기·발전 설비", "보통"),
 "003010": ("기계장비", "건설기계 유통", "보통"),
 "211270": ("방산", "위성통신 단말·위성 제작", "보통"),
 "252990": ("반도체.후공", "프로브카드용 세라믹 기판", "보통"),
 "190510": ("생활.가전", "카메라 모듈", "낮음"),
 "003350": ("생활.화장", "화장품 제조", "높음"),
 "089860": ("기타", "렌터카·렌탈", "보통"),
 "425420": ("반도체.후공", "반도체 테스트 소켓·보드", "보통"),
 "439960": ("로봇", "로봇 (이름 기준, 사업 확인 필요)", "낮음"),
 "490470": ("반도체.기타", "반도체 설계 하우스(ASIC)", "높음"),
 "158430": ("IT서비스", "금융 보안 인증", "보통"),
 "121600": ("에너지.보관", "2차전지 도전재(CNT)", "높음"),
 "150900": ("IT서비스", "보안 SW", "높음"),
 "322000": ("에너지.생산", "태양광 모듈", "높음"),
 "080580": ("반도체.후공", "반도체 테스트 소켓", "높음"),
 "109610": ("건설", "건축 자재 (확인 필요)", "낮음"),
 "008830": ("기계장비", "기어·감속기", "보통"),
 "036710": ("반도체.후공", "반도체 기판(PCB) 지주", "보통"),
 "089590": ("해외.운송", "항공", "높음"),
 "001210": ("생활.가전", "조명", "낮음"),
 "086450": ("생활.제약", "제약·화장품", "높음"),
 "439090": ("생활.화장", "화장품", "높음"),
 "232680": ("로봇", "반도체 웨이퍼 이송 로봇", "보통"),
 "078350": ("반도체.후공", "메모리 모듈", "보통"),
 "389260": ("에너지.생산", "풍력·태양광 발전 EPC", "보통"),
 "272450": ("해외.운송", "항공", "높음"),
 "290690": ("바이오.신물질", "사업 확인 필요 (KRX 전기전자)", "낮음"),
 "295310": ("소재.금속", "고순도 특수금속", "높음"),
 "396300": ("로봇", "로봇 (이름 기준, 사업 확인 필요)", "낮음"),
 "123690": ("생활.화장", "화장품", "높음"),
 "014950": ("생활.제약", "제약", "보통"),
 "170920": ("반도체.전공", "반도체·디스플레이 공정 화학", "보통"),
 "079650": ("건설", "건설 자재 (확인 필요)", "낮음"),
 "460940": ("로봇", "로봇 (이름 기준, 사업 확인 필요)", "낮음"),
 "084670": ("기타", "고속버스 운송", "보통"),
 "122640": ("반도체.장비", "반도체 공정 장비", "높음"),
 "399720": ("반도체.기타", "반도체 설계 하우스", "높음"),
 "033790": ("기타", "사업 확인 필요 (KRX 전기전자)", "낮음"),
 "002320": ("해외.운송", "물류·택배", "보통"),
 "105740": ("기계장비", "산업용 밸브·피팅", "보통"),
 "098120": ("반도체.후공", "반도체 테스트 소켓", "높음"),
 "025980": ("기타", "리조트", "보통"),
 "430690": ("IT서비스", "보안 SW", "높음"),
 "083450": ("반도체.장비", "스크러버·칠러", "높음"),
 "204620": ("기타", "택스리펀드", "보통"),
 "420770": ("반도체.장비", "기판 검사장비", "높음"),
 "332570": ("기타", "사업 확인 필요 (KRX 전기전자)", "낮음"),
 "059090": ("반도체.장비", "반도체 장비용 세라믹 부품", "보통"),
 "417840": ("반도체.장비", "웨이퍼 습도제어(N2 퍼지) 장비", "높음"),
 "017900": ("반도체.기타", "광센서·전력반도체", "보통"),
 "091580": ("에너지.보관", "2차전지 캔", "높음"),
 "052710": ("반도체.기타", "세라믹 칩 부품", "낮음"),
 "079900": ("기계장비", "콘크리트 펌프트럭 (이름의 '로봇'과 달리 건설기계)", "높음"),
 "006110": ("에너지.보관", "2차전지 알루미늄박", "높음"),
}


def main():
    S5 = HERE / "out" / "stage5"
    L = pd.DataFrame([(t[0], t[1], t[2], "core") for t in TICKER_LIST] + [(t[0], t[1], t[2], "extend") for t in EXTEND_LIST],
                     columns=["티커", "종목", "우리 섹터", "구분"])
    sm = K.load("krx_sector_members", set="indices")
    sm = sm[~sm["code"].astype(str).isin(SECTOR_SKIP_CODES)]
    last = sm["snap"].astype(str).max(); x = sm[sm["snap"].astype(str) == last].copy()
    x["n"] = x.groupby("code")["ticker"].transform("size")
    krx = x.sort_values(["ticker", "n"]).drop_duplicates("ticker").set_index("ticker")["name"]
    meta = K.load("meta", columns=["name", "mktcap"]).reset_index()
    nm = meta.dropna(subset=["name"]).groupby("ticker")["name"].last()
    cap = meta[meta["date"] == "2026-11-30"].set_index("ticker")["mktcap"]
    L["KRX 업종"] = L["티커"].map(krx).fillna("(없음)")
    L["시총(억)"] = (L["티커"].map(cap) / 1e8).round(0)
    L = L.sort_values(["우리 섹터", "시총(억)"], ascending=[True, False])
    L.to_csv(S5 / "sector_widebus.csv", index=False, encoding="utf-8-sig")
    ct = pd.crosstab(L["KRX 업종"], L["우리 섹터"])
    rows = []
    for k, r in ct.iterrows():
        r = r[r > 0].sort_values(ascending=False)
        rows.append({"KRX 업종": k, "와이드버스 종목 수": int(r.sum()), "우리 섹터 분포": ", ".join(f"{i} {v}" for i, v in r.items())})
    pd.DataFrame(rows).sort_values("와이드버스 종목 수", ascending=False).to_csv(S5 / "sector_crosstab.csv", index=False, encoding="utf-8-sig")
    # 신규 86 — 12-03 U300 중 와이드버스 밖, 20일 거래대금 순
    pan = pd.read_parquet(HERE / "out" / "panel.parquet", columns=["date", "ticker", "market"])
    d = pd.Timestamp("2026-12-03"); s = pan[pan["date"] == d].set_index("ticker")["market"]
    wb = set(L["티커"]); new = [t for t in s.index if t not in wb]
    px = K.load("prices", columns=["close", "volume"]).reset_index()
    px = px[(px["date"] <= d) & (px["date"] > d - pd.Timedelta(days=45))].drop_duplicates(["date", "ticker"])
    px["v"] = px["close"] * px["volume"]
    a20 = px.sort_values("date").groupby("ticker").tail(20).groupby("ticker")["v"].mean()
    out = pd.DataFrame({"티커": new})
    out["종목"] = out["티커"].map(nm); out["시장"] = out["티커"].map(s)
    out["KRX 업종"] = out["티커"].map(krx).fillna("(없음)")
    out["제안 섹터"] = out["티커"].map(lambda t: P.get(t, ("?", "", ""))[0])
    out["사업 메모 (클로이 추정)"] = out["티커"].map(lambda t: P.get(t, ("", "제안 없음", ""))[1])
    out["확신도"] = out["티커"].map(lambda t: P.get(t, ("", "", "낮음"))[2])
    out["20일 거래대금(억)"] = (out["티커"].map(a20) / 1e8).round(0)
    out["시총(억)"] = (out["티커"].map(cap) / 1e8).round(0)
    out["새 유니버스(7천억·50억)"] = (out["시총(억)"] >= 7000) & (out["20일 거래대금(억)"] >= 50)
    out["케인 확정 섹터"] = ""
    out = out.sort_values("20일 거래대금(억)", ascending=False)
    miss = set(new) - set(P)
    print("제안 없는 티커:", miss, "| 제안 중 86 밖:", set(P) - set(new))
    out.to_csv(S5 / "sector_new86.csv", index=False, encoding="utf-8-sig")
    print(len(out), "종목 ·", out["확신도"].value_counts().to_dict(), "· 새 유니버스 들어옴", int(out["새 유니버스(7천억·50억)"].sum()))
    print(out["제안 섹터"].value_counts().to_string())


if __name__ == "__main__":
    main()
