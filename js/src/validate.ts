// Stands in for app/schemas.py: required fields and the types of optional ones.
import { isObject, type Json } from "./common.js";
import { InvalidRequestBody, parseJson, type Request } from "./http.js";

type Check = (value: Json) => boolean;

export const str: Check = (v) => typeof v === "string";
export const bool: Check = (v) => typeof v === "boolean";
export const int: Check = (v) => Number.isInteger(v);
export const num: Check = (v) => typeof v === "number";
export const obj: Check = isObject;
export const listOf = (check: Check): Check => (v) => Array.isArray(v) && v.every(check);
export const either = (...checks: Check[]): Check => (v) => checks.some((check) => check(v));

/** Parse the body and check it like a pydantic model: required fields present, optional ones null or the right type. */
export function validateBody(request: Request, required: Record<string, Check>, optional: Record<string, Check>): Record<string, Json> {
  const payload = parseJson(request);
  if (!isObject(payload)) throw new InvalidRequestBody();
  for (const [key, check] of Object.entries(required)) {
    if (!check(payload[key])) throw new InvalidRequestBody();
  }
  for (const [key, check] of Object.entries(optional)) {
    if (payload[key] !== undefined && payload[key] !== null && !check(payload[key])) throw new InvalidRequestBody();
  }
  return payload;
}
