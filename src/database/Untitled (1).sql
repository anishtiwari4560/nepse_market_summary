-- 1. Create Warehouse
CREATE WAREHOUSE IF NOT EXISTS nepse_data
    WITH
    WAREHOUSE_SIZE = 'X-SMALL'
    AUTO_SUSPEND = 60
    AUTO_RESUME = TRUE;

-- 2. Use Warehouse
USE WAREHOUSE nepse_data;


-- 3. Create Database
CREATE DATABASE IF NOT EXISTS nepse_db;

-- 4. Use Database
USE DATABASE nepse_db;


-- 5. Create Schema
CREATE SCHEMA IF NOT EXISTS nepse_schema;

-- 6. Use Schema
USE SCHEMA nepse_schema;


-- 7. Create Floorsheet Table
CREATE TABLE IF NOT EXISTS floorsheet (
    transaction_no INTEGER,
    symbol VARCHAR(20),
    buyer VARCHAR(50),
    seller VARCHAR(50),
    quantity INTEGER,
    rate NUMBER(18,2),
    amount NUMBER(18,2),
    sector VARCHAR(100),
    date DATE
);




CREATE TABLE IF NOT EXISTS SCRIPT_DATA (
    sno INTEGER,
    symbol VARCHAR(20),
    conf VARCHAR(50),
    open NUMBER(18,2),
    high NUMBER(18,2),
    low NUMBER(18,2),
    close NUMBER(18,2),
    ltp NUMBER(18,2),
    close_ltp NUMBER(18,2),
    close_ltp_pct NUMBER(10,2),
    vwap NUMBER(18,2),
    vol NUMBER(18,0),
    prev_close NUMBER(18,2),
    turnover NUMBER(18,2),
    trans INTEGER,
    diff NUMBER(18,2),
    range NUMBER(18,2),
    diff_pct NUMBER(10,2),
    range_pct NUMBER(10,2),
    vwap_pct NUMBER(10,2),
    days_120 NUMBER(18,2),
    days_180 NUMBER(18,2),
    weeks_52_high NUMBER(18,2),
    weeks_52_low NUMBER(18,2),
    market VARCHAR(50),
    date DATE
);


CREATE TABLE IF NOT EXISTS sector_data (
    date DATE,

    banking_subindex_open NUMBER(18,2),
    banking_subindex_high NUMBER(18,2),
    banking_subindex_low NUMBER(18,2),
    banking_subindex_close NUMBER(18,2),
    banking_subindex_point NUMBER(18,2),
    banking_subindex_pct_change NUMBER(10,2),
    banking_subindex_turnover NUMBER(18,2),

    development_bank_index_open NUMBER(18,2),
    development_bank_index_high NUMBER(18,2),
    development_bank_index_low NUMBER(18,2),
    development_bank_index_close NUMBER(18,2),
    development_bank_index_point NUMBER(18,2),
    development_bank_index_pct_change NUMBER(10,2),
    development_bank_index_turnover NUMBER(18,2),

    finance_index_open NUMBER(18,2),
    finance_index_high NUMBER(18,2),
    finance_index_low NUMBER(18,2),
    finance_index_close NUMBER(18,2),
    finance_index_point NUMBER(18,2),
    finance_index_pct_change NUMBER(10,2),
    finance_index_turnover NUMBER(18,2),

    hotels_and_tourism_open NUMBER(18,2),
    hotels_and_tourism_high NUMBER(18,2),
    hotels_and_tourism_low NUMBER(18,2),
    hotels_and_tourism_close NUMBER(18,2),
    hotels_and_tourism_point NUMBER(18,2),
    hotels_and_tourism_pct_change NUMBER(10,2),
    hotels_and_tourism_turnover NUMBER(18,2),

    hydropower_index_open NUMBER(18,2),
    hydropower_index_high NUMBER(18,2),
    hydropower_index_low NUMBER(18,2),
    hydropower_index_close NUMBER(18,2),
    hydropower_index_point NUMBER(18,2),
    hydropower_index_pct_change NUMBER(10,2),
    hydropower_index_turnover NUMBER(18,2),

    investment_open NUMBER(18,2),
    investment_high NUMBER(18,2),
    investment_low NUMBER(18,2),
    investment_close NUMBER(18,2),
    investment_point NUMBER(18,2),
    investment_pct_change NUMBER(10,2),
    investment_turnover NUMBER(18,2),

    life_insurance_open NUMBER(18,2),
    life_insurance_high NUMBER(18,2),
    life_insurance_low NUMBER(18,2),
    life_insurance_close NUMBER(18,2),
    life_insurance_point NUMBER(18,2),
    life_insurance_pct_change NUMBER(10,2),
    life_insurance_turnover NUMBER(18,2),

    manufacturing_and_processing_open NUMBER(18,2),
    manufacturing_and_processing_high NUMBER(18,2),
    manufacturing_and_processing_low NUMBER(18,2),
    manufacturing_and_processing_close NUMBER(18,2),
    manufacturing_and_processing_point NUMBER(18,2),
    manufacturing_and_processing_pct_change NUMBER(10,2),
    manufacturing_and_processing_turnover NUMBER(18,2),

    microfinance_index_open NUMBER(18,2),
    microfinance_index_high NUMBER(18,2),
    microfinance_index_low NUMBER(18,2),
    microfinance_index_close NUMBER(18,2),
    microfinance_index_point NUMBER(18,2),
    microfinance_index_pct_change NUMBER(10,2),
    microfinance_index_turnover NUMBER(18,2),

    mutual_fund_open NUMBER(18,2),
    mutual_fund_high NUMBER(18,2),
    mutual_fund_low NUMBER(18,2),
    mutual_fund_close NUMBER(18,2),
    mutual_fund_point NUMBER(18,2),
    mutual_fund_pct_change NUMBER(10,2),
    mutual_fund_turnover NUMBER(18,2),

    non_life_insurance_open NUMBER(18,2),
    non_life_insurance_high NUMBER(18,2),
    non_life_insurance_low NUMBER(18,2),
    non_life_insurance_close NUMBER(18,2),
    non_life_insurance_point NUMBER(18,2),
    non_life_insurance_pct_change NUMBER(10,2),
    non_life_insurance_turnover NUMBER(18,2),

    others_index_open NUMBER(18,2),
    others_index_high NUMBER(18,2),
    others_index_low NUMBER(18,2),
    others_index_close NUMBER(18,2),
    others_index_point NUMBER(18,2),
    others_index_pct_change NUMBER(10,2),
    others_index_turnover NUMBER(18,2),

    trading_index_open NUMBER(18,2),
    trading_index_high NUMBER(18,2),
    trading_index_low NUMBER(18,2),
    trading_index_close NUMBER(18,2),
    trading_index_point NUMBER(18,2),
    trading_index_pct_change NUMBER(10,2),
    trading_index_turnover NUMBER(18,2)
);
use NEPSE_DB;
CREATE TABLE IF NOT EXISTS market_summary (
    date DATE,

    nepse_open NUMBER(18,2),
    nepse_high NUMBER(18,2),
    nepse_low NUMBER(18,2),
    nepse_close NUMBER(18,2),
    nepse_point_change NUMBER(18,2),
    nepse_pct_change NUMBER(10,2),
    nepse_turnover NUMBER(18,2),

    sensitive_open NUMBER(18,2),
    sensitive_high NUMBER(18,2),
    sensitive_low NUMBER(18,2),
    sensitive_close NUMBER(18,2),
    sensitive_point_change NUMBER(18,2),
    sensitive_pct_change NUMBER(10,2),
    sensitive_turnover NUMBER(18,2),

    float_open NUMBER(18,2),
    float_high NUMBER(18,2),
    float_low NUMBER(18,2),
    float_close NUMBER(18,2),
    float_point_change NUMBER(18,2),
    float_pct_change NUMBER(10,2),
    float_turnover NUMBER(18,2),

    sensitive_float_open NUMBER(18,2),
    sensitive_float_high NUMBER(18,2),
    sensitive_float_low NUMBER(18,2),
    sensitive_float_close NUMBER(18,2),
    sensitive_float_point_change NUMBER(18,2),
    sensitive_float_pct_change NUMBER(10,2),
    sensitive_float_turnover NUMBER(18,2));