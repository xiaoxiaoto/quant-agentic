"""逐笔复核通用积存金流水的银行归属、报价可见性及份额变动。"""

import argparse
import csv
import io
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = timezone(timedelta(hours=8))
DAY = "2026-12-10"


class LedgerReview:
    @staticmethod
    def _time(value):
        return datetime.fromisoformat(value)

    @classmethod
    def _quote(cls, conn, event, reference):
        table = "reference_quotes" if reference else "quotes"
        predicate = "product_code='CMBC-JCJ'" if reference else "source_id='SYNTHETIC_CMBC-JCJ'"
        fields = "price,price_side" if reference else "bid_price,ask_price,is_synthetic"
        # 按实际接收与可见时间双重截断，只报告最近已留存的报价。
        row = conn.execute(
            f"""SELECT id,source_id,received_at_utc,available_at_utc,quote_at_utc,
            quality_state,is_tradable,{fields} FROM {table} WHERE {predicate}
            AND julianday(available_at_utc)<=julianday(?) AND julianday(received_at_utc)<=julianday(?)
            ORDER BY julianday(available_at_utc) DESC,id DESC LIMIT 1""",
            (event, event),
        ).fetchone()
        if row:
            assert cls._time(row["received_at_utc"]) <= cls._time(event)
            assert cls._time(row["available_at_utc"]) <= cls._time(event)
        return dict(row) if row else None

    @classmethod
    def extract(cls, db):
        with sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN")
            tables = (
                "alerts",
                "batch_instructions",
                "runtime_state",
                "kronos_trading_records",
                "position_state_machines",
                "kronos_trading_controls",
                "kronos_backtests",
            )
            counts = {name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in tables}
            orders = []
            for row in conn.execute(
                """
                SELECT seq,scope,instrument_id,substr(bank_order_id,1,3) AS bank_prefix,
                       order_type,direction,state,requested_grams,filled_grams,fee,execution_price,
                       bank_event_at,received_at,json_extract(raw_json,'$.limit_price') AS limit_price,
                       json_extract(raw_json,'$.batch_price') AS batch_price
                FROM ledger_orders
                WHERE date(coalesce(bank_event_at,received_at),'+8 hours')=? OR date(received_at,'+8 hours')=?
                ORDER BY seq
            """,
                (DAY, DAY),
            ):
                order = dict(row)
                for name in ("requested_grams", "filled_grams", "fee", "execution_price"):
                    order[name] = str(order[name])
                event = order["bank_event_at"] or order["received_at"]
                order["cmbc_reference"] = cls._quote(conn, event, True)
                order["cmbc_paper"] = cls._quote(conn, event, False)
                orders.append(order)
            holdings = []
            first_czb = None
            for row in conn.execute(
                """
                SELECT id, collected_at, checked_at, raw_json FROM jd_collection_snapshots
                WHERE scope LIKE 'holdings:%' AND date(checked_at,'+8 hours')>=?
                AND date(collected_at,'+8 hours')<=? ORDER BY collected_at
            """,
                (DAY, DAY),
            ):
                banks = {
                    p["bankCode"]: str(p["totalGram"])
                    for p in json.loads(row["raw_json"])["holdingList"]
                    if p["bankCode"] in {"CMBC", "CZB"}
                }
                czb_grams = Decimal(banks.pop("CZB"))
                if first_czb is None:
                    first_czb = czb_grams
                banks["CZB_offset"] = str(czb_grams - first_czb)
                holdings.append(
                    {
                        "id": row["id"],
                        "collected_at": row["collected_at"],
                        "checked_at": row["checked_at"],
                        "grams": banks,
                    }
                )
            controls = [
                dict(r)
                for r in conn.execute(
                    "SELECT scope,risk_state,kill_switch_active,updated_at FROM control_state ORDER BY scope"
                )
            ]
            reports = [dict(r) for r in conn.execute("SELECT as_of,matched FROM reconciliation_reports ORDER BY id")]
            meta = [dict(r) for r in conn.execute("SELECT scope,updated_at FROM ledger_meta ORDER BY scope")]
            return {
                "day": DAY,
                "timezone": "+08:00",
                "table_counts_all_dates": counts,
                "orders": orders,
                "holdings": holdings,
                "control_snapshots": controls,
                "reconciliation_reports": reports,
                "ledger_meta": meta,
            }

    @classmethod
    def review(cls, data):
        out = io.StringIO(newline="")
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "流水序号",
                "银行事件时间_上海",
                "记账范围",
                "品种字段",
                "银行号前缀",
                "订单类型",
                "状态",
                "方向",
                "成交克数",
                "执行价_元每克",
                "费用_元",
                "推算净现金变动_元",
                "记录限价",
                "事前持仓快照",
                "事后持仓快照",
                "民生份额变动_克",
                "浙商份额变动_克",
                "与订单同向同量",
                "民生参考价行号",
                "民生参考价",
                "参考价龄_秒",
                "民生模拟双边行号",
                "模拟买盘",
                "模拟卖盘",
                "民生成交归属",
            ]
        )
        for order in data["orders"]:
            event = cls._time(order["bank_event_at"])
            before = [p for p in data["holdings"] if cls._time(p["checked_at"]) <= event]
            after = [p for p in data["holdings"] if cls._time(p["collected_at"]) >= event]
            prev, nxt = before[-1], after[0]
            delta = {b: Decimal(nxt["grams"][b]) - Decimal(prev["grams"][b]) for b in ("CZB_offset", "CMBC")}
            grams = Decimal(order["filled_grams"])
            signed = grams if order["direction"] == "BUY" else -grams
            net = -signed * Decimal(order["execution_price"]) - Decimal(order["fee"])
            ref, paper = order["cmbc_reference"], order["cmbc_paper"]
            supported = order["bank_prefix"] == "CZB" and delta["CZB_offset"] == signed and delta["CMBC"] == 0
            writer.writerow(
                [
                    order["seq"],
                    event.astimezone(LOCAL).isoformat(),
                    order["scope"],
                    order["instrument_id"],
                    order["bank_prefix"],
                    order["order_type"],
                    order["state"],
                    order["direction"],
                    grams,
                    order["execution_price"],
                    order["fee"],
                    format(net, ".2f"),
                    order["limit_price"],
                    prev["id"],
                    nxt["id"],
                    delta["CMBC"],
                    delta["CZB_offset"],
                    delta["CZB_offset"] == signed,
                    ref["id"] if ref else "",
                    ref["price"] if ref else "",
                    (event - cls._time(ref["quote_at_utc"])).total_seconds() if ref else "",
                    paper["id"] if paper else "",
                    paper["bid_price"] if paper else "",
                    paper["ask_price"] if paper else "",
                    "排除：浙商前缀及持仓变动相符" if supported else "待证",
                ]
            )
        return out.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="从原库重查并与随包证据逐字段比较")
    parser.add_argument("--create", action="store_true", help="从冻结库首次生成证据和逐笔表")
    args = parser.parse_args()
    evidence = HERE / "ledger_evidence.json"
    review = HERE / "ledger_events.csv"
    if args.create:
        if not args.source:
            parser.error("--create 需要 --source")
        data = LedgerReview.extract(args.source)
        evidence.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        review.write_text(LedgerReview.review(data), encoding="utf-8")
    else:
        data = json.loads(evidence.read_text(encoding="utf-8"))
        if args.source and LedgerReview.extract(args.source) != data:
            raise SystemExit("原库投影与冻结证据存在差异")
        if review.read_text(encoding="utf-8") != LedgerReview.review(data):
            raise SystemExit("逐笔表与从证据重算的结果存在差异")
        print(f"复核一致：{len(data['orders'])} 条跨银行订单，{len(data['holdings'])} 份持仓快照")
