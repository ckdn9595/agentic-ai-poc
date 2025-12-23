"""
샘플 데이터베이스 생성 스크립트

┌─────────────────────────────────────────────────────────────────┐
│                    📊 샘플 데이터 구조                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  products (상품)                                                │
│    └── 카테고리별 다양한 상품들                                 │
│                                                                 │
│  customers (고객)                                               │
│    └── 멤버십 등급을 가진 고객들                                │
│                                                                 │
│  orders (주문)                                                  │
│    └── 고객의 상품 주문 내역                                    │
│                                                                 │
│  관계:                                                          │
│    customers (1) ─── (N) orders                                │
│    products  (1) ─── (N) orders                                │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

이 데이터베이스는 Agentic RAG의 SQL 검색 기능을 테스트하기 위해 사용됩니다.
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timedelta
import random

# 데이터베이스 파일 경로
DB_PATH = Path(__file__).parent / "store.db"


def create_tables(conn: sqlite3.Connection):
    """테이블 생성"""
    cursor = conn.cursor()

    # 상품 테이블
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,           -- 상품명
            category TEXT NOT NULL,       -- 카테고리
            price INTEGER NOT NULL,       -- 가격 (원)
            stock INTEGER NOT NULL,       -- 재고 수량
            is_premium BOOLEAN DEFAULT 0, -- 프리미엄 상품 여부
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 고객 테이블
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,           -- 고객명
            email TEXT UNIQUE NOT NULL,   -- 이메일
            membership TEXT DEFAULT 'bronze', -- 멤버십 등급
            points INTEGER DEFAULT 0,     -- 보유 포인트
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # 주문 테이블
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,    -- 주문 수량
            total_price INTEGER NOT NULL, -- 총 금액
            status TEXT DEFAULT 'pending', -- 주문 상태
            order_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (customer_id) REFERENCES customers(id),
            FOREIGN KEY (product_id) REFERENCES products(id)
        )
    """)

    conn.commit()
    print("✅ 테이블 생성 완료")


def insert_sample_data(conn: sqlite3.Connection):
    """샘플 데이터 삽입"""
    cursor = conn.cursor()

    # 상품 데이터
    products = [
        # (name, category, price, stock, is_premium)
        ("맥북 프로 16인치", "전자기기", 3500000, 10, True),
        ("아이폰 15 Pro", "전자기기", 1550000, 25, True),
        ("에어팟 프로 2", "전자기기", 359000, 50, False),
        ("애플 워치 SE", "전자기기", 329000, 30, False),
        ("프리미엄 노트북 스탠드", "악세서리", 89000, 100, True),
        ("무선 충전기", "악세서리", 45000, 200, False),
        ("USB-C 허브", "악세서리", 79000, 150, False),
        ("프리미엄 키보드", "악세서리", 199000, 40, True),
        ("유기농 견과류 세트", "식품", 35000, 80, False),
        ("프리미엄 커피 원두", "식품", 28000, 120, True),
        ("비타민 세트", "건강", 45000, 60, False),
        ("운동 매트", "스포츠", 39000, 90, False),
    ]

    cursor.executemany(
        "INSERT INTO products (name, category, price, stock, is_premium) VALUES (?, ?, ?, ?, ?)",
        products
    )
    print(f"✅ {len(products)}개 상품 추가")

    # 고객 데이터
    customers = [
        ("김철수", "kim@example.com", "bronze", 5000),
        ("이영희", "lee@example.com", "silver", 15000),
        ("박민수", "park@example.com", "gold", 45000),
        ("정수진", "jung@example.com", "vip", 120000),
        ("최동현", "choi@example.com", "silver", 8000),
    ]

    cursor.executemany(
        "INSERT INTO customers (name, email, membership, points) VALUES (?, ?, ?, ?)",
        customers
    )
    print(f"✅ {len(customers)}명 고객 추가")

    # 주문 데이터 (최근 30일 내 랜덤 주문)
    orders = []
    statuses = ["pending", "processing", "shipped", "delivered", "cancelled", "returned"]

    for _ in range(20):
        customer_id = random.randint(1, len(customers))
        product_id = random.randint(1, len(products))
        quantity = random.randint(1, 3)

        # 상품 가격 조회
        cursor.execute("SELECT price FROM products WHERE id = ?", (product_id,))
        price = cursor.fetchone()[0]

        total_price = price * quantity
        status = random.choice(statuses)

        # 랜덤 날짜 (최근 30일)
        days_ago = random.randint(0, 30)
        order_date = (datetime.now() - timedelta(days=days_ago)).strftime("%Y-%m-%d %H:%M:%S")

        orders.append((customer_id, product_id, quantity, total_price, status, order_date))

    cursor.executemany(
        "INSERT INTO orders (customer_id, product_id, quantity, total_price, status, order_date) VALUES (?, ?, ?, ?, ?, ?)",
        orders
    )
    print(f"✅ {len(orders)}개 주문 추가")

    conn.commit()


def show_sample_queries(conn: sqlite3.Connection):
    """샘플 쿼리 결과 출력"""
    cursor = conn.cursor()

    print("\n" + "=" * 60)
    print("📊 데이터베이스 미리보기")
    print("=" * 60)

    # 가장 비싼 상품
    print("\n[가장 비싼 상품 TOP 3]")
    cursor.execute("SELECT name, price, category FROM products ORDER BY price DESC LIMIT 3")
    for row in cursor.fetchall():
        print(f"  - {row[0]}: {row[1]:,}원 ({row[2]})")

    # VIP 고객 정보
    print("\n[VIP 고객]")
    cursor.execute("SELECT name, email, points FROM customers WHERE membership = 'vip'")
    for row in cursor.fetchall():
        print(f"  - {row[0]} ({row[1]}): {row[2]:,} 포인트")

    # 최근 주문 현황
    print("\n[주문 상태별 현황]")
    cursor.execute("""
        SELECT status, COUNT(*), SUM(total_price)
        FROM orders
        GROUP BY status
    """)
    for row in cursor.fetchall():
        print(f"  - {row[0]}: {row[1]}건, {row[2]:,}원")


def main():
    """메인 실행"""
    # 기존 DB 삭제
    if DB_PATH.exists():
        DB_PATH.unlink()
        print(f"🗑️  기존 데이터베이스 삭제: {DB_PATH}")

    # 새 DB 생성
    conn = sqlite3.connect(DB_PATH)
    print(f"📁 새 데이터베이스 생성: {DB_PATH}")

    try:
        create_tables(conn)
        insert_sample_data(conn)
        show_sample_queries(conn)
        print("\n✨ 데이터베이스 설정 완료!")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
