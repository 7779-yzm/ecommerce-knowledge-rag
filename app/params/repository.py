"""商品参数库：MySQL（生产）与 SQLite（本地演示）双实现，schema 完全一致。

表结构采用长表（键值对），一行存一个 SKU 的一个参数：
sku_id / sku_name / category / brand / model / param_name / param_value / unit / update_time / source_url
"""
from __future__ import annotations

import json
import logging
import sqlite3
from abc import ABC, abstractmethod
from pathlib import Path

from ..config import Settings

logger = logging.getLogger(__name__)

CREATE_SQLITE = """
CREATE TABLE IF NOT EXISTS product_params (
    sku_id      TEXT NOT NULL,
    sku_name    TEXT NOT NULL,
    category    TEXT,
    brand       TEXT,
    model       TEXT,
    param_name  TEXT NOT NULL,
    param_value TEXT NOT NULL,
    unit        TEXT,
    update_time TEXT,
    source_url  TEXT,
    PRIMARY KEY (sku_id, param_name)
);
CREATE INDEX IF NOT EXISTS idx_sku_param ON product_params (sku_id, param_name);
"""

CREATE_MYSQL = """
CREATE TABLE IF NOT EXISTS product_params (
    sku_id      VARCHAR(64)  NOT NULL,
    sku_name    VARCHAR(128) NOT NULL,
    category    VARCHAR(64),
    brand       VARCHAR(64),
    model       VARCHAR(64),
    param_name  VARCHAR(64)  NOT NULL,
    param_value VARCHAR(255) NOT NULL,
    unit        VARCHAR(32),
    update_time DATE,
    source_url  VARCHAR(512),
    PRIMARY KEY (sku_id, param_name),
    KEY idx_sku_param (sku_id, param_name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
"""


class BaseParamRepository(ABC):
    name = "base"

    @abstractmethod
    def get_param(self, sku_id: str, param_name: str) -> dict | None: ...

    @abstractmethod
    def list_skus(self) -> list[dict]: ...

    @abstractmethod
    def list_params(self, sku_id: str | None = None) -> list[dict]: ...

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def execute_template(self, sql: str, params: tuple) -> list[dict]:
        """执行经过白名单校验的固定模板（占位符统一用 ?）。"""


def _row_to_dict(row: sqlite3.Row | dict) -> dict:
    return dict(row)


class SQLiteParamRepository(BaseParamRepository):
    name = "sqlite"

    def __init__(self, settings: Settings) -> None:
        self.path = settings.sqlite_file
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(CREATE_SQLITE)
        self.conn.commit()
        if self.count() == 0:
            self._seed(settings.data_dir / "product_params.json")

    def _seed(self, source: Path) -> None:
        if not source.exists():
            logger.warning("参数种子文件不存在：%s", source)
            return
        rows = json.loads(source.read_text(encoding="utf-8"))
        self.conn.executemany(
            """INSERT OR REPLACE INTO product_params
               (sku_id, sku_name, category, brand, model, param_name, param_value, unit, update_time, source_url)
               VALUES (:sku_id, :sku_name, :category, :brand, :model, :param_name, :param_value, :unit, :update_time, :source_url)""",
            rows,
        )
        self.conn.commit()
        logger.info("商品参数表初始化：%d 行", len(rows))

    def get_param(self, sku_id: str, param_name: str) -> dict | None:
        cursor = self.conn.execute(
            "SELECT param_value, unit, update_time, source_url, sku_name FROM product_params WHERE sku_id = ? AND param_name = ?",
            (sku_id, param_name),
        )
        row = cursor.fetchone()
        return _row_to_dict(row) if row else None

    def list_skus(self) -> list[dict]:
        cursor = self.conn.execute(
            "SELECT sku_id, sku_name, category, brand, model, COUNT(*) AS param_count FROM product_params GROUP BY sku_id ORDER BY sku_id"
        )
        return [dict(row) for row in cursor.fetchall()]

    def list_params(self, sku_id: str | None = None) -> list[dict]:
        if sku_id:
            cursor = self.conn.execute("SELECT * FROM product_params WHERE sku_id = ? ORDER BY param_name", (sku_id,))
        else:
            cursor = self.conn.execute("SELECT * FROM product_params ORDER BY sku_id, param_name")
        return [dict(row) for row in cursor.fetchall()]

    def param_names(self) -> list[str]:
        cursor = self.conn.execute("SELECT DISTINCT param_name FROM product_params ORDER BY param_name")
        return [row[0] for row in cursor.fetchall()]

    def count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM product_params").fetchone()[0])

    def execute_template(self, sql: str, params: tuple) -> list[dict]:
        cursor = self.conn.execute(sql, params)
        return [_row_to_dict(row) for row in cursor.fetchall()]


class MySQLParamRepository(BaseParamRepository):
    name = "mysql"

    def __init__(self, settings: Settings) -> None:
        import pymysql  # 延迟导入

        self.settings = settings
        self.conn = pymysql.connect(
            host=settings.mysql_host,
            port=settings.mysql_port,
            user=settings.mysql_user,
            password=settings.mysql_password,
            charset="utf8mb4",
            autocommit=True,
            cursorclass=pymysql.cursors.DictCursor,
        )
        with self.conn.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {settings.mysql_database} DEFAULT CHARSET utf8mb4")
            cursor.execute(f"USE {settings.mysql_database}")
            for statement in filter(None, CREATE_MYSQL.split(";")):
                cursor.execute(statement)
        if self.count() == 0:
            self._seed(settings.data_dir / "product_params.json")

    def _seed(self, source: Path) -> None:
        if not source.exists():
            return
        rows = json.loads(source.read_text(encoding="utf-8"))
        with self.conn.cursor() as cursor:
            cursor.executemany(
                """INSERT INTO product_params
                   (sku_id, sku_name, category, brand, model, param_name, param_value, unit, update_time, source_url)
                   VALUES (%(sku_id)s, %(sku_name)s, %(category)s, %(brand)s, %(model)s, %(param_name)s,
                           %(param_value)s, %(unit)s, %(update_time)s, %(source_url)s)
                   ON DUPLICATE KEY UPDATE param_value=VALUES(param_value), unit=VALUES(unit), update_time=VALUES(update_time)""",
                rows,
            )
        logger.info("MySQL 参数表初始化：%d 行", len(rows))

    def get_param(self, sku_id: str, param_name: str) -> dict | None:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT param_value, unit, update_time, source_url, sku_name FROM product_params WHERE sku_id = %s AND param_name = %s",
                (sku_id, param_name),
            )
            return cursor.fetchone()

    def list_skus(self) -> list[dict]:
        with self.conn.cursor() as cursor:
            cursor.execute(
                "SELECT sku_id, sku_name, category, brand, model, COUNT(*) AS param_count FROM product_params GROUP BY sku_id ORDER BY sku_id"
            )
            return list(cursor.fetchall())

    def list_params(self, sku_id: str | None = None) -> list[dict]:
        with self.conn.cursor() as cursor:
            if sku_id:
                cursor.execute("SELECT * FROM product_params WHERE sku_id = %s ORDER BY param_name", (sku_id,))
            else:
                cursor.execute("SELECT * FROM product_params ORDER BY sku_id, param_name")
            return list(cursor.fetchall())

    def param_names(self) -> list[str]:
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT DISTINCT param_name FROM product_params ORDER BY param_name")
            return [row["param_name"] for row in cursor.fetchall()]

    def count(self) -> int:
        with self.conn.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS total FROM product_params")
            return int(cursor.fetchone()["total"])

    def execute_template(self, sql: str, params: tuple) -> list[dict]:
        with self.conn.cursor() as cursor:
            cursor.execute(sql.replace("?", "%s"), params)
            return list(cursor.fetchall())


def build_param_repository(settings: Settings) -> BaseParamRepository:
    if settings.db_backend.lower() == "mysql":
        try:
            return MySQLParamRepository(settings)
        except Exception as exc:  # noqa: BLE001 - 无 MySQL 服务时降级
            logger.warning("MySQL 连接失败（%s），回退到 SQLite 参数库", exc)
    return SQLiteParamRepository(settings)
