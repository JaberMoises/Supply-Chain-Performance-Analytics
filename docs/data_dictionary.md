# Data Dictionary

## 1. Project Overview

This document describes the main fields used in the Supply Chain Performance Analytics project.

The project uses the DataCo SMART SUPPLY CHAIN dataset to analyze order information, shipping performance, product characteristics, and late delivery risk.

The original dataset contains 180,519 order-item records and 53 source columns.

The Silver layer contains a curated dataset with 39 columns, including business attributes and ingestion metadata.

## 2. Data Structure

The dataset follows an order-item structure.

- Each record represents an individual order item.
- Multiple items may belong to the same order.
- `order_item_id` uniquely identifies each order item.
- `order_id` identifies the customer order.

## 3. Main Identifiers

| Column | Description |
|---|---|
| `order_item_id` | Unique identifier for an order item. |
| `order_id` | Order identifier. |
| `order_customer_id` | Customer identifier. |
| `order_item_cardprod_id` | Product identifier associated with the order item. |
| `product_card_id` | Product catalog identifier. |

## 4. Order and Shipping Information

| Column | Description |
|---|---|
| `order_date` | Date and time when the order was placed. |
| `shipping_date` | Date and time when the order was shipped. |
| `shipping_mode` | Shipping service selected for the order. |
| `days_for_shipment_scheduled` | Scheduled shipping duration in days. |
| `days_for_shipping_real` | Actual shipping duration in days. |
| `delivery_status` | Delivery status associated with the order item. |
| `late_delivery_risk` | Binary indicator of late delivery risk (0 = not late, 1 = late). |

## 5. Product Information

| Column | Description |
|---|---|
| `category_name` | Product category. |
| `department_name` | Product department. |
| `order_item_quantity` | Quantity of the product ordered. |
| `order_item_product_price` | Product price associated with the order item. |
| `order_item_discount_rate` | Discount rate applied to the order item. |

## 6. Geographic Information

| Column | Description |
|---|---|
| `market` | Geographic market associated with the order. |
| `order_region` | Geographic region associated with the order. |
| `order_city` | Destination city associated with the order. |
| `order_country` | Destination country associated with the order. |

## 7. Derived Features

The following features were derived from `order_date` for machine learning:

| Feature | Description |
|---|---|
| `order_year` | Year when the order was placed. |
| `order_month` | Month when the order was placed. |
| `order_day_of_week` | Day of the week when the order was placed (1 = Sunday, 7 = Saturday in Spark). |
| `order_hour` | Hour when the order was placed. |

## 8. Data Quality and Governance

The following data quality considerations were addressed:

- Duplicate order-item identifiers were checked.
- Missing values were evaluated during data profiling.
- Date and numeric fields were converted to appropriate data types.
- Customer personal information and low-utility fields were excluded from the analytical Silver dataset.
- The original source file and ingestion timestamp were retained as metadata.

## 9. Machine Learning Target

The classification target is:

`late_delivery_risk`

This field indicates whether an order item was delivered later than its scheduled shipping duration.

The target is defined by the relationship between:

- `days_for_shipping_real`
- `days_for_shipment_scheduled`

Post-delivery information was excluded from the model features to avoid target leakage.

## 10. Notes

This dictionary documents the main business and analytical fields used in the project. It is not intended to represent every column available in the original source dataset.
